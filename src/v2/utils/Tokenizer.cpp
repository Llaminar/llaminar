/**
 * @file Tokenizer.cpp
 * @brief Native BPE tokenizer implementation
 * @author David Sanftenberg
 * @date 2025
 *
 * Implements Byte Pair Encoding (BPE) tokenization by reading vocabulary
 * directly from GGUF metadata. Unicode pre-tokenization is selected by the
 * declared policy and bounds every merge; decoded byte equality alone does
 * not establish that a prompt uses the token IDs seen during training.
 */

#include "Tokenizer.h"
#include "Logger.h"
#include "../loaders/ModelContext.h"
#include "../loaders/ModelLoader.h"
#include <algorithm>
#include <sstream>
#include <queue>
#include <stdexcept>

namespace llaminar2
{

    // ============================================================================
    // BPETokenizer Implementation
    // ============================================================================

    std::shared_ptr<BPETokenizer> BPETokenizer::create(std::shared_ptr<ModelContext> model_ctx)
    {
        if (!model_ctx)
        {
            LOG_ERROR("[BPETokenizer] ModelContext is null");
            return nullptr;
        }

        return create(model_ctx->model().metadata);
    }

    std::shared_ptr<BPETokenizer> BPETokenizer::create(const std::map<std::string, GGUFValue>& metadata)
    {
        auto tokenizer = std::shared_ptr<BPETokenizer>(new BPETokenizer());
        try
        {
            if (!tokenizer->initializeFromMetadata(metadata)) return nullptr;
        }
        catch (const std::exception& error)
        {
            LOG_ERROR("[BPETokenizer] Metadata admission failed: " << error.what());
            return nullptr;
        }

        LOG_DEBUG("[BPETokenizer] Initialized (vocab_size=" << tokenizer->vocab_size() << ")");
        return tokenizer;
    }

    bool BPETokenizer::initializeFromMetadata(const std::map<std::string, GGUFValue>& metadata)
    {
        const auto model = metadata.find("tokenizer.ggml.model");
        if (model == metadata.end() || model->second.type != GGUFValueType::STRING ||
            model->second.asString() != "gpt2")
            throw std::invalid_argument("BPETokenizer requires tokenizer.ggml.model='gpt2'");
        const auto pre = metadata.find("tokenizer.ggml.pre");
        if (pre == metadata.end() || pre->second.type != GGUFValueType::STRING)
            throw std::invalid_argument("Missing STRING tokenizer.ggml.pre; token boundaries cannot be inferred");
        const auto pre_profile = parseTextPreTokenizerProfile(pre->second.asString());
        pre_tokenizer_ = std::make_unique<TextPreTokenizer>(pre_profile);
        ignore_merges_ = (pre_profile == TextPreTokenizerProfile::TekkenNum3 ||
                          pre_profile == TextPreTokenizerProfile::Qwen4);

        // Extract vocabulary tokens
        auto tokens_it = metadata.find("tokenizer.ggml.tokens");
        if (tokens_it == metadata.end() || tokens_it->second.type != GGUFValueType::ARRAY)
        {
            LOG_ERROR("[BPETokenizer] Missing tokenizer.ggml.tokens in metadata");
            return false;
        }

        // Load vocabulary from stored string array
        vocab_ = tokens_it->second.asStringArray();
        if (vocab_.empty())
        {
            LOG_ERROR("[BPETokenizer] Empty vocabulary");
            return false;
        }

        // Build reverse mapping
        for (size_t i = 0; i < vocab_.size(); ++i)
        {
            vocab_map_[vocab_[i]] = i;
        }

        // Extract BPE merges
        auto merges_it = metadata.find("tokenizer.ggml.merges");
        if (merges_it != metadata.end() && merges_it->second.type == GGUFValueType::ARRAY)
        {
            const auto &merge_strings = merges_it->second.asStringArray();
            merges_.reserve(merge_strings.size());
            merge_result_ids_.resize(merge_strings.size(), -1);

            // Parse merge strings "token1 token2" into pairs
            for (size_t i = 0; i < merge_strings.size(); ++i)
            {
                const auto &merge_str = merge_strings[i];
                size_t space_pos = merge_str.find(' ');
                if (space_pos != std::string::npos)
                {
                    std::string first = merge_str.substr(0, space_pos);
                    std::string second = merge_str.substr(space_pos + 1);
                    merges_.emplace_back(first, second);
                    merge_ranks_[{first, second}] = static_cast<int>(i);

                    // Integer optimization
                    auto it1 = vocab_map_.find(first);
                    auto it2 = vocab_map_.find(second);
                    auto it3 = vocab_map_.find(first + second);

                    if (it1 != vocab_map_.end() && it2 != vocab_map_.end())
                    {
                        merge_ranks_int_[{it1->second, it2->second}] = static_cast<int>(i);
                    }
                    if (it3 != vocab_map_.end())
                    {
                        merge_result_ids_[i] = it3->second;
                    }
                }
            }
        }

        // Extract special token IDs
        auto get_uint_metadata = [&metadata](const std::string &key, int default_val) -> int
        {
            auto it = metadata.find(key);
            if (it != metadata.end())
            {
                return it->second.asUInt32();
            }
            return default_val;
        };

        bos_token_ = get_uint_metadata("tokenizer.ggml.bos_token_id", 0);
        eos_token_ = get_uint_metadata("tokenizer.ggml.eos_token_id", 0);
        pad_token_ = get_uint_metadata("tokenizer.ggml.padding_token_id", 0);

        // Initialize byte-level encoder (GPT-2 style)
        initializeByteEncoder();

        // Initialize byte to token ID map
        byte_to_token_id_.resize(256, -1);
        for (int i = 0; i < 256; ++i)
        {
            std::string s = byte_encoder_[i];
            auto it = vocab_map_.find(s);
            if (it != vocab_map_.end())
            {
                byte_to_token_id_[i] = it->second;
            }
            else
                throw std::invalid_argument("Byte-BPE vocabulary is missing byte " + std::to_string(i));
        }

        LOG_DEBUG("[BPETokenizer] Initialized with " << vocab_.size() << " tokens, "
                                                     << merges_.size() << " merges");
        LOG_DEBUG("[BPETokenizer] Special tokens: BOS=" << bos_token_
                                                        << ", EOS=" << eos_token_
                                                        << ", PAD=" << pad_token_);

        // Initialize special tokens for proper encoding
        initializeSpecialTokens(metadata);

        // Load chat template from metadata if available
        auto chat_template_it = metadata.find("tokenizer.chat_template");
        if (chat_template_it != metadata.end() && chat_template_it->second.type == GGUFValueType::STRING)
        {
            chat_template_string_ = chat_template_it->second.asString();
            if (!chat_template_string_.empty())
            {
                // Pass BOS/EOS as strings for Jinja2 template variables
                std::string bos_str = (bos_token_ >= 0 && bos_token_ < static_cast<int>(vocab_.size()))
                                          ? vocab_[bos_token_]
                                          : "";
                std::string eos_str = (eos_token_ >= 0 && eos_token_ < static_cast<int>(vocab_.size()))
                                          ? vocab_[eos_token_]
                                          : "";
                chat_template_ = ChatTemplate::create(chat_template_string_,
                                                       bos_str, eos_str);
                if (chat_template_)
                {
                    LOG_DEBUG("[BPETokenizer] Loaded chat template: "
                             << chatTemplateTypeName(chat_template_->type()));
                }
                else
                {
                    LOG_WARN("[BPETokenizer] Failed to parse chat template");
                }
            }
        }
        else
        {
            LOG_DEBUG("[BPETokenizer] No chat template in model metadata");
        }

        // Initialize stop tokens (must be after chat template detection)
        initializeStopTokens();

        return true;
    }

    void BPETokenizer::initializeByteEncoder()
    {
        byte_encoder_.resize(256);
        // GPT-2 byte-level encoding
        // Maps bytes to printable Unicode characters to avoid control chars
        //
        // The GPT-2 scheme treats bytes as Unicode codepoints:
        // - Printable ASCII (33-126): identity mapping (single byte UTF-8)
        // - Latin-1 Supplement (161-172, 174-255): identity mapping BUT stored as UTF-8
        // - Other bytes (0-32, 127-160, 173): map to U+0100 + n
        //
        // Important: For bytes >= 128, even "identity" mappings need UTF-8 encoding
        // because the vocab stores them as UTF-8 strings.
        int n = 0;
        for (int b = 0; b < 256; ++b)
        {
            if (b >= 33 && b <= 126)
            {
                // Printable ASCII: single-byte identity mapping
                byte_encoder_[b] = std::string(1, static_cast<char>(b));
                byte_decoder_[std::string(1, static_cast<char>(b))] = b;
            }
            else if ((b >= 161 && b <= 172) || (b >= 174 && b <= 255))
            {
                // Latin-1 Supplement: identity mapping (codepoint == byte value)
                // but needs UTF-8 encoding for bytes >= 128
                int codepoint = b; // Identity: codepoint equals byte value
                // UTF-8 encoding for codepoints 0x80-0xFF: 110000xx 10xxxxxx
                char utf8[3];
                utf8[0] = static_cast<char>(0xC0 | ((codepoint >> 6) & 0x1F));
                utf8[1] = static_cast<char>(0x80 | (codepoint & 0x3F));
                utf8[2] = '\0';
                std::string encoded(utf8, 2);
                byte_encoder_[b] = encoded;
                byte_decoder_[encoded] = b;
            }
            else
            {
                // Non-printable: map to Unicode U+0100 + n
                // Must encode as UTF-8 (2 bytes for U+0100 to U+07FF)
                int codepoint = 256 + n;
                // UTF-8 encoding for codepoints 0x0100-0x07FF: 110xxxxx 10xxxxxx
                char utf8[3];
                utf8[0] = static_cast<char>(0xC0 | ((codepoint >> 6) & 0x1F));
                utf8[1] = static_cast<char>(0x80 | (codepoint & 0x3F));
                utf8[2] = '\0';
                std::string encoded(utf8, 2);
                byte_encoder_[b] = encoded;
                byte_decoder_[encoded] = b;
                n++;
            }
        }
    }

    void BPETokenizer::initializeSpecialTokens(const std::map<std::string, GGUFValue> &metadata)
    {
        // GGUF token type constants
        constexpr uint32_t TOKEN_TYPE_CONTROL = 3;
        constexpr uint32_t TOKEN_TYPE_USER_DEFINED = 4;

        // Try to use GGUF token_type metadata for accurate special token detection.
        // This correctly identifies all control/added tokens including those that
        // don't follow the <|...|> pattern (e.g., <think>, </think>, <tts_pad>).
        const uint32_t *token_types = nullptr;
        size_t token_type_count = 0;
        auto type_it = metadata.find("tokenizer.ggml.token_type");
        if (type_it != metadata.end() && !type_it->second.data.empty())
        {
            token_types = reinterpret_cast<const uint32_t *>(type_it->second.data.data());
            token_type_count = type_it->second.data.size() / sizeof(uint32_t);
        }

        if (token_types && token_type_count >= vocab_.size())
        {
            // Use GGUF token types: mark CONTROL and USER_DEFINED tokens as special
            for (size_t i = 0; i < vocab_.size(); ++i)
            {
                uint32_t ttype = token_types[i];
                if (ttype == TOKEN_TYPE_CONTROL || ttype == TOKEN_TYPE_USER_DEFINED)
                {
                    const std::string &token = vocab_[i];
                    // Skip empty tokens and single-char tokens (byte-level fallbacks)
                    if (token.size() >= 2)
                    {
                        special_tokens_.emplace_back(token, static_cast<int>(i));
                    }
                }
            }
            LOG_DEBUG("[BPETokenizer] Using GGUF token types for special token detection");
        }
        else
        {
            // Fallback: pattern-match <|...|> tokens (original heuristic)
            for (size_t i = 0; i < vocab_.size(); ++i)
            {
                const std::string &token = vocab_[i];
                if (token.size() >= 5 &&
                    token[0] == '<' && token[1] == '|' &&
                    token[token.size() - 1] == '>' && token[token.size() - 2] == '|')
                {
                    special_tokens_.emplace_back(token, static_cast<int>(i));
                }
            }
            LOG_DEBUG("[BPETokenizer] Using pattern-based special token detection (no GGUF token types)");
        }

        // Sort by length descending (longest first) for greedy matching
        // This ensures <|im_start|> is matched before <|im|> if both existed
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto &a, const auto &b)
                  {
                      return a.first.length() > b.first.length();
                  });

        if (!special_tokens_.empty())
        {
            LOG_DEBUG("[BPETokenizer] Found " << special_tokens_.size()
                                              << " special tokens (e.g., "
                                              << special_tokens_[0].first << " -> "
                                              << special_tokens_[0].second << ")");
        }
    }

    void BPETokenizer::initializeStopTokens()
    {
        // Always include EOS token as a stop token
        stop_tokens_.clear();
        if (eos_token_ >= 0)
        {
            stop_tokens_.push_back(eos_token_);
            LOG_DEBUG("[BPETokenizer] Added EOS as stop token: " << eos_token_);
        }

        // Add chat-template-specific stop tokens
        // These are tokens that indicate end of assistant response
        std::vector<std::string> additional_stop_patterns;

        if (chat_template_)
        {
            ChatTemplateType template_type = chat_template_->type();

            switch (template_type)
            {
            case ChatTemplateType::CHATML:
            case ChatTemplateType::PHI4:
                // ChatML-based templates use <|im_end|> to end turns
                additional_stop_patterns.push_back("<|im_end|>");
                break;

            case ChatTemplateType::LLAMA3:
                // Llama 3 uses <|eot_id|> for end of turn
                additional_stop_patterns.push_back("<|eot_id|>");
                break;

            case ChatTemplateType::GEMMA:
                // Gemma uses <end_of_turn>
                additional_stop_patterns.push_back("<end_of_turn>");
                break;

            case ChatTemplateType::PHI3:
                // Phi-3 uses <|end|>
                additional_stop_patterns.push_back("<|end|>");
                break;

            case ChatTemplateType::ZEPHYR:
                // Zephyr uses <|endoftext|> which should already be EOS
                // but add it explicitly in case EOS is different
                additional_stop_patterns.push_back("<|endoftext|>");
                break;

            case ChatTemplateType::MISTRAL_V1:
            case ChatTemplateType::MISTRAL_V3:
            case ChatTemplateType::MISTRAL_V7:
            case ChatTemplateType::LLAMA2:
            case ChatTemplateType::VICUNA:
            case ChatTemplateType::DEEPSEEK:
            case ChatTemplateType::DEEPSEEK2:
            case ChatTemplateType::DEEPSEEK3:
            case ChatTemplateType::DEEPSEEK_V4:
            case ChatTemplateType::DEEPSEEK_V41:
            case ChatTemplateType::COMMAND_R:
            case ChatTemplateType::UNKNOWN:
            default:
                // These typically just use EOS token
                break;
            }
        }

        // Look up token IDs for additional stop patterns
        for (const auto &pattern : additional_stop_patterns)
        {
            LOG_DEBUG("[BPETokenizer] Looking for stop pattern: " << pattern);
            bool found = false;

            // Check in special_tokens_ first (faster)
            for (const auto &[token_str, token_id] : special_tokens_)
            {
                if (token_str == pattern)
                {
                    found = true;
                    // Don't add duplicates
                    if (std::find(stop_tokens_.begin(), stop_tokens_.end(), token_id) == stop_tokens_.end())
                    {
                        stop_tokens_.push_back(token_id);
                        LOG_DEBUG("[BPETokenizer] Added stop token: " << pattern << " -> " << token_id);
                    }
                    else
                    {
                        LOG_DEBUG("[BPETokenizer] Stop token already exists: " << pattern << " -> " << token_id);
                    }
                    break;
                }
            }

            if (!found)
            {
                // Fall back to vocab lookup
                auto it = vocab_map_.find(pattern);
                if (it != vocab_map_.end())
                {
                    if (std::find(stop_tokens_.begin(), stop_tokens_.end(), it->second) == stop_tokens_.end())
                    {
                        stop_tokens_.push_back(it->second);
                        LOG_DEBUG("[BPETokenizer] Added stop token from vocab: " << pattern << " -> " << it->second);
                    }
                }
                else
                {
                    LOG_WARN("[BPETokenizer] Stop pattern not found in vocabulary: " << pattern);
                }
            }
        }

        // Log stop tokens
        if (stop_tokens_.size() > 1)
        {
            std::stringstream ss;
            ss << "[BPETokenizer] Stop tokens: ";
            for (size_t i = 0; i < stop_tokens_.size(); ++i)
            {
                if (i > 0)
                    ss << ", ";
                ss << stop_tokens_[i];
                // Try to show token text
                if (stop_tokens_[i] >= 0 && stop_tokens_[i] < static_cast<int>(vocab_.size()))
                {
                    ss << " (" << vocab_[stop_tokens_[i]] << ")";
                }
            }
            LOG_INFO(ss.str());
        }
    }

    bool BPETokenizer::is_stop_token(int token_id) const
    {
        return std::find(stop_tokens_.begin(), stop_tokens_.end(), token_id) != stop_tokens_.end();
    }

    std::vector<int> BPETokenizer::encodeWithSpecialTokens(const std::string &text) const
    {
        // Added/control tokens delimit the Unicode pre-tokenizer's subjects.
        if (special_tokens_.empty())
        {
            return encodeOrdinaryText(text);
        }

        std::vector<int> result;
        size_t pos = 0;

        while (pos < text.size())
        {
            // Try to match a special token at current position
            bool matched = false;
            for (const auto &[token_str, token_id] : special_tokens_)
            {
                if (pos + token_str.size() <= text.size() &&
                    text.compare(pos, token_str.size(), token_str) == 0)
                {
                    // Found special token
                    result.push_back(token_id);
                    pos += token_str.size();
                    matched = true;
                    break;
                }
            }

            if (!matched)
            {
                // Find next special token or end of string
                size_t next_special = text.size();
                for (const auto &[token_str, token_id] : special_tokens_)
                {
                    size_t found = text.find(token_str, pos);
                    if (found != std::string::npos && found < next_special)
                    {
                        next_special = found;
                    }
                }

                // Pre-tokenize ordinary text before merging any bytes. A whole
                // segment may round-trip correctly while using untrained IDs.
                const auto segment = std::string_view(text).substr(pos, next_special - pos);
                if (!segment.empty())
                {
                    auto bpe_tokens = encodeOrdinaryText(segment);
                    result.insert(result.end(), bpe_tokens.begin(), bpe_tokens.end());
                }
                pos = next_special;
            }
        }

        return result;
    }

    std::vector<int> BPETokenizer::encode(const std::string &text,
                                          bool add_bos,
                                          bool add_eos) const
    {
        std::vector<int> tokens;

        if (add_bos)
        {
            tokens.push_back(bos_token_);
        }

        if (text.empty())
        {
            if (add_eos)
            {
                tokens.push_back(eos_token_);
            }
            return tokens;
        }

        // Apply BPE tokenization with special token handling
        // This splits on special tokens (like <|im_start|>) and applies BPE
        // only to non-special segments, preserving special token IDs
        auto bpe_tokens = encodeWithSpecialTokens(text);

        // Append BPE tokens
        tokens.insert(tokens.end(), bpe_tokens.begin(), bpe_tokens.end());

        if (add_eos)
        {
            tokens.push_back(eos_token_);
        }

        return tokens;
    }

    std::string BPETokenizer::decode(const std::vector<int> &tokens,
                                     bool remove_special) const
    {
        std::string result;

        for (int token_id : tokens)
        {
            // Skip special tokens if requested
            if (remove_special &&
                (token_id == bos_token_ || token_id == eos_token_ || token_id == pad_token_))
            {
                continue;
            }

            if (token_id >= 0 && token_id < static_cast<int>(vocab_.size()))
            {
                result += vocab_[token_id];
            }
        }

        // Decode byte-level representation back to UTF-8
        result = unicodeToBytes(result);

        return result;
    }

    std::string BPETokenizer::decode_token(int token) const
    {
        if (token >= 0 && token < static_cast<int>(vocab_.size()))
        {
            return unicodeToBytes(vocab_[token]);
        }
        return "";
    }

    std::vector<int> BPETokenizer::encodeOrdinaryText(std::string_view text) const
    {
        std::vector<int> result;
        const auto normalized = pre_tokenizer_->normalize(text);
        for (const auto span : pre_tokenizer_->split(normalized))
        {
            auto tokens = applyBPE(span);
            result.insert(result.end(), tokens.begin(), tokens.end());
        }
        return result;
    }

    std::vector<int> BPETokenizer::applyBPE(std::string_view text) const
    {
        // Optimized BPE implementation using priority queue
        // Time complexity: O(n log n) instead of O(n²)
        //
        // Algorithm:
        // 1. Initialize tokens from bytes
        // 2. Build priority queue of all valid merges (sorted by rank)
        // 3. Pop best merge, apply it, update affected neighbors in queue
        // 4. Repeat until no more merges

        if (text.empty())
        {
            return {};
        }

        // Tekken/Tiktoken-style vocabularies emit whole pre-tokenized words directly
        // when the exact byte-encoded string exists in vocab_map_, matching llama.cpp's
        // ignore_merges policy.
        if (ignore_merges_)
        {
            std::string encoded;
            encoded.reserve(text.size() * 2);
            for (unsigned char c : text)
            {
                encoded += byte_encoder_[c];
            }
            auto whole_it = vocab_map_.find(encoded);
            if (whole_it != vocab_map_.end())
            {
                return {whole_it->second};
            }
        }

        // Convert text to initial token sequence (one token per byte)
        std::vector<int> tokens;
        tokens.reserve(text.size());
        for (unsigned char c : text)
        {
            // Admission proves complete byte coverage; no byte may be dropped.
            tokens.push_back(byte_to_token_id_[c]);
        }

        if (tokens.size() <= 1)
        {
            return tokens;
        }

        // Use a linked-list style structure for efficient merging
        // Each element stores: token_id, prev_idx, next_idx, is_valid
        struct Node
        {
            int token_id;
            int prev; // -1 if first
            int next; // -1 if last
            bool valid;
        };

        std::vector<Node> nodes(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i)
        {
            nodes[i].token_id = tokens[i];
            nodes[i].prev = (i > 0) ? static_cast<int>(i - 1) : -1;
            nodes[i].next = (i < tokens.size() - 1) ? static_cast<int>(i + 1) : -1;
            nodes[i].valid = true;
        }

        // Priority queue: (rank, position) - lower rank = higher priority
        // We use negative rank so std::priority_queue (max-heap) gives us min-rank first
        using PQEntry = std::pair<int, int>; // (rank, position)
        std::priority_queue<PQEntry, std::vector<PQEntry>, std::greater<PQEntry>> pq;

        // Helper to add a merge candidate to the queue
        auto add_merge_candidate = [&](int pos)
        {
            if (pos < 0 || !nodes[pos].valid)
                return;
            int next_pos = nodes[pos].next;
            if (next_pos < 0 || !nodes[next_pos].valid)
                return;

            auto it = merge_ranks_int_.find({nodes[pos].token_id, nodes[next_pos].token_id});
            if (it != merge_ranks_int_.end())
            {
                pq.push({it->second, pos});
            }
        };

        // Initialize queue with all valid merge pairs
        for (size_t i = 0; i < nodes.size(); ++i)
        {
            add_merge_candidate(static_cast<int>(i));
        }

        // Process merges
        while (!pq.empty())
        {
            auto [rank, pos] = pq.top();
            pq.pop();

            // Skip if this node was already merged/invalidated
            if (!nodes[pos].valid)
                continue;
            int next_pos = nodes[pos].next;
            if (next_pos < 0 || !nodes[next_pos].valid)
                continue;

            // Verify the merge is still valid (tokens haven't changed)
            auto it = merge_ranks_int_.find({nodes[pos].token_id, nodes[next_pos].token_id});
            if (it == merge_ranks_int_.end() || it->second != rank)
                continue;

            // Get the merged token
            int new_token_id = merge_result_ids_[rank];
            if (new_token_id == -1)
                continue;

            // Apply the merge: update pos, invalidate next_pos
            nodes[pos].token_id = new_token_id;
            nodes[next_pos].valid = false;

            // Update linked list
            int new_next = nodes[next_pos].next;
            nodes[pos].next = new_next;
            if (new_next >= 0)
            {
                nodes[new_next].prev = pos;
            }

            // Add new merge candidates for affected pairs
            add_merge_candidate(nodes[pos].prev); // prev + pos (now merged)
            add_merge_candidate(pos);             // pos (merged) + new_next
        }

        // Collect valid tokens
        std::vector<int> result;
        result.reserve(tokens.size()); // Upper bound
        for (int i = 0; i >= 0 && static_cast<size_t>(i) < nodes.size();)
        {
            if (nodes[i].valid)
            {
                result.push_back(nodes[i].token_id);
            }
            i = nodes[i].next;
            if (i < 0)
                break;
        }

        // Handle edge case: if linked list traversal missed the first valid node
        if (result.empty())
        {
            for (const auto &node : nodes)
            {
                if (node.valid)
                {
                    result.push_back(node.token_id);
                }
            }
        }

        return result;
    }

    std::string BPETokenizer::bytesToUnicode(const std::string &text) const
    {
        std::string result;
        result.reserve(text.size());
        for (unsigned char c : text)
        {
            result += byte_encoder_[c];
        }
        return result;
    }

    std::string BPETokenizer::unicodeToBytes(const std::string &text) const
    {
        std::string result;
        result.reserve(text.size());

        for (size_t i = 0; i < text.size();)
        {
            unsigned char b1 = static_cast<unsigned char>(text[i]);

            // Check for 3-byte UTF-8 sequence FIRST (for higher codepoints)
            // UTF-8 pattern: 1110xxxx 10xxxxxx 10xxxxxx
            if (i + 2 < text.size() &&
                (b1 & 0xF0) == 0xE0 &&
                (static_cast<unsigned char>(text[i + 1]) & 0xC0) == 0x80 &&
                (static_cast<unsigned char>(text[i + 2]) & 0xC0) == 0x80)
            {
                std::string utf8_char(text.data() + i, 3);
                auto utf8_it = byte_decoder_.find(utf8_char);
                if (utf8_it != byte_decoder_.end())
                {
                    result += static_cast<char>(utf8_it->second);
                    i += 3;
                    continue;
                }
                // Not in byte_decoder - pass through as-is (real UTF-8 char)
                result += utf8_char;
                i += 3;
                continue;
            }

            // Check for 2-byte UTF-8 sequence (for GPT-2 encoded non-printable bytes)
            // UTF-8 pattern: 110xxxxx 10xxxxxx
            // This includes Ġ (U+0120) = \xc4\xa0 which maps to space
            if (i + 1 < text.size() && (b1 & 0xE0) == 0xC0)
            {
                unsigned char b2 = static_cast<unsigned char>(text[i + 1]);
                if ((b2 & 0xC0) == 0x80)
                {
                    std::string utf8_char(text.data() + i, 2);
                    auto utf8_it = byte_decoder_.find(utf8_char);
                    if (utf8_it != byte_decoder_.end())
                    {
                        result += static_cast<char>(utf8_it->second);
                        i += 2;
                        continue;
                    }
                    // Not in byte_decoder - pass through as-is (real UTF-8 char)
                    result += utf8_char;
                    i += 2;
                    continue;
                }
            }

            // Single-byte: try lookup in byte_decoder (for printable ASCII)
            std::string ch(1, text[i]);
            auto it = byte_decoder_.find(ch);
            if (it != byte_decoder_.end())
            {
                result += static_cast<char>(it->second);
                ++i;
                continue;
            }

            // No match found - pass through as-is
            result += text[i];
            ++i;
        }
        return result;
    }

    // ============================================================================
    // Chat Template Implementation
    // ============================================================================

    ChatTemplateType BPETokenizer::getChatTemplateType() const
    {
        if (chat_template_)
        {
            return chat_template_->type();
        }
        return ChatTemplateType::UNKNOWN;
    }

    void BPETokenizer::setChatTemplate(std::unique_ptr<ChatTemplate> tmpl)
    {
        chat_template_ = std::move(tmpl);
        if (chat_template_)
        {
            LOG_DEBUG("[BPETokenizer] Chat template set to: " << chatTemplateTypeName(chat_template_->type()));
        }
    }

    std::vector<int> BPETokenizer::encodeChat(
        const std::vector<ChatMessage> &messages,
        bool add_generation_prompt,
        const std::string &tools_json) const
    {
        return encodeChat(messages, add_generation_prompt, tools_json, true);
    }

    std::vector<int> BPETokenizer::encodeChat(
        const std::vector<ChatMessage> &messages,
        bool add_generation_prompt,
        const std::string &tools_json,
        bool enable_thinking) const
    {
        // BOS is not added here because the template typically writes it.
        if (chat_template_)
            return encodeChat(messages, ChatEncodingOptions{add_generation_prompt, enable_thinking, std::nullopt, tools_json});
        return encode(applyTemplate(messages, add_generation_prompt, tools_json, enable_thinking), false, false);
    }

    std::vector<int> BPETokenizer::encodeChat(
        const std::vector<ChatMessage> &messages,
        const ChatEncodingOptions &options) const
    {
        if (!chat_template_)
            throw std::invalid_argument("BPETokenizer::encodeChat requires a chat template for typed rendering");
        // The template (or native encoder) emits BOS itself.
        return encodePrompt(chat_template_->render(messages, options));
    }

    std::vector<int> BPETokenizer::encodePrompt(const RenderedPrompt &prompt) const
    {
        if (!prompt.control)
            return encode(prompt.text, false, false);
        const std::string_view text(prompt.text);
        std::vector<int> tokens;
        std::size_t at = 0;
        const auto ordinary = [&](std::size_t end) {
            if (end == at) return;
            const auto more = encodeOrdinaryText(text.substr(at, end - at));
            tokens.insert(tokens.end(), more.begin(), more.end());
        };
        for (const auto &control : *prompt.control)
        {
            if (!control.size || control.begin < at || control.begin > text.size() || control.size > text.size() - control.begin)
                throw std::invalid_argument("The places of the control tokens must ascend without overlap inside the prompt");
            ordinary(control.begin);
            at = control.begin + control.size;
            const auto spelling = text.substr(control.begin, control.size);
            const auto token = std::find_if(special_tokens_.begin(), special_tokens_.end(), [&](const auto &entry) { return entry.first == spelling; });
            if (token == special_tokens_.end())
                throw std::runtime_error("The vocabulary has no control token " + std::string(spelling) + ", which the chat format of this model needs");
            tokens.push_back(token->second);
        }
        ordinary(text.size());
        return tokens;
    }

    std::string BPETokenizer::applyTemplate(
        const std::vector<ChatMessage> &messages,
        bool add_generation_prompt,
        const std::string &tools_json) const
    {
        return applyTemplate(messages, add_generation_prompt, tools_json, true);
    }

    std::string BPETokenizer::applyTemplate(
        const std::vector<ChatMessage> &messages,
        bool add_generation_prompt,
        const std::string &tools_json,
        bool enable_thinking) const
    {
        if (!chat_template_)
        {
            LOG_WARN("[BPETokenizer] No chat template available, using fallback format");
            // Simple fallback: concatenate role: content pairs
            std::string result;
            for (const auto &msg : messages)
            {
                result += msg.role + ": " + msg.content + "\n";
            }
            if (add_generation_prompt)
            {
                result += "assistant: ";
            }
            return result;
        }

        return chat_template_->apply(messages, add_generation_prompt, enable_thinking, tools_json);
    }

    // ============================================================================
    // Factory Function
    // ============================================================================

    std::shared_ptr<ITokenizer> createTokenizer(std::shared_ptr<ModelContext> model_ctx)
    {
        // For now, all architectures use BPETokenizer
        // In future, could add architecture detection and dispatch to
        // specialized implementations (e.g., SentencePiece for some models)
        return BPETokenizer::create(model_ctx);
    }

} // namespace llaminar2

#!/usr/bin/env python3
## @file build_public_docs.py
# @brief Render archived release proofs without inventing or rerunning qualification.
"""Build public documentation from authored Markdown and published evidence.

GitHub releases own the archive. Each build reads every published dated release,
preserves its attached reports byte-for-byte, and projects their recorded results
into human-readable pages. The release publisher remains the certification
authority: this consumer checks receipt consistency, never reruns inference or
rejudges old measurements against today's high-water marks. Nothing is written
to the source tree, model cache, registry, or Git branches.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from html import escape
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import publish_master_release as release
import rc_release_contract as rc_contract
from production_artifacts import digest, positive, write_json
from published_benchmark_chart import topology_label
import run_published_image_suite as suite
from wait_for_master_image_gate import github_json

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class PublishedEvidence:
    """One published release and its unchanged, mutually consistent reports."""

    metadata: dict
    assets: Path
    pair: dict
    manifest: dict
    e2e: dict
    benchmarks: dict
    result: dict
    preflight: dict | None = None
    accuracy: dict | None = None
    coding: dict | None = None
    rc_qfn: dict | None = None

    @property
    def tag(self) -> str:
        """Return the validated path-safe dated release identity."""
        return self.metadata["tag_name"]


def published_releases(repository: str) -> tuple[list[dict], str | None]:
    """Page through the entire archive; GitHub's latest pointer owns the alias."""
    published = []
    page = 1
    while True:
        rows = github_json(f"repos/{repository}/releases", "per_page=100", f"page={page}")
        published.extend(row for row in rows
                         if not row["draft"] and not row["prerelease"]
                         and release.RELEASE_TAG.fullmatch(row["tag_name"]))
        if len(rows) < 100:
            break
        page += 1
    tags = [row["tag_name"] for row in published]
    if len(tags) != len(set(tags)):
        raise ValueError("duplicate published release tags")
    if not published:
        return [], None
    latest = github_json(f"repos/{repository}/releases/latest")["tag_name"]
    if latest not in tags:
        raise ValueError("latest release is not in the published release archive")

    def sort_key(row: dict) -> tuple:
        match = release.DATE_TAG.fullmatch(row["tag_name"])
        if match:
            return (row.get("published_at") or "", match.group("day"), int(match.group("sequence")), row["tag_name"])
        return (row.get("published_at") or "", "", 0, row["tag_name"])

    published.sort(key=sort_key, reverse=True)
    return published, latest


def download_assets(repository: str, metadata: dict, destination: Path) -> None:
    """Download the publisher's exact named public assets, without wildcards."""
    attached = [asset["name"] for asset in metadata["assets"]]
    if "rc-certificate.json" in attached:
        lane_ids = rc_contract.archived_rc_lane_ids(attached)
        names = rc_contract.rc_release_asset_names(lane_ids)
    elif "release-certificate.json" in attached:
        names = release.release_asset_names(legacy_rc=False)
    elif "release-candidate.json" in attached:
        names = release.release_asset_names(legacy_rc=True)
    else:
        names = release.release_asset_sources(
            Path("e2e"), Path("benchmarks"),
            model_kld=any(name in {'kld-avx2.json', 'kld-avx512.json'} for name in attached))
    if any(attached.count(name) != 1 for name in names):
        raise ValueError(f"{metadata['tag_name']}: missing or duplicate certificate assets")
    destination.mkdir(parents=True)
    command = ["gh", "release", "download", metadata["tag_name"], "--repo", repository,
               "--dir", str(destination)]
    for name in names:
        command.extend(["--pattern", name])
    subprocess.run(command, check=True)


def read_json(path: Path) -> dict:
    """Read one required certificate object, rejecting non-object payloads."""
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path.name}")
    return value


def load_evidence(repository: str, metadata: dict, assets: Path) -> PublishedEvidence:
    """Check the archived receipt and complete image/matrix/report relationships.

    The release has already passed the publishing gate. Rechecking its original
    digests prevents a truncated or mixed download from being displayed as a
    certificate. Historical comparisons stay bound to their recorded baseline,
    not the current checkout's upward-only high-water file.
    """
    tag = metadata["tag_name"]
    if (not release.RELEASE_TAG.fullmatch(tag) or metadata.get("draft") is not False
            or metadata.get("prerelease") is not False or not metadata.get("published_at")):
        raise ValueError("documentation requires a published vetted release")
    datetime.fromisoformat(metadata["published_at"].replace("Z", "+00:00"))
    if any(asset["name"] == "rc-certificate.json" for asset in metadata["assets"]):
        return load_rc_qfn_evidence(repository, metadata, assets)
    pair = read_json(assets / "image-pair.json")
    suite.validate_pair(pair)
    trunk_cert = any(asset['name'] == 'release-certificate.json' for asset in metadata['assets'])
    legacy_rc = any(asset['name'] == 'release-candidate.json' for asset in metadata['assets'])
    allowed_branches = {"master"} if trunk_cert else {"master", "develop"}
    if pair["repository"].lower() != repository.lower() or pair["branch"] not in allowed_branches:
        raise ValueError("release image pair belongs to a different repository or branch")
    manifest = read_json(assets / "matrix.json")
    cells = suite.validate_manifest(manifest, pair["source"]["revision"])
    expected = {row["case"]: row for row in cells}
    rc = trunk_cert or legacy_rc
    receipt = read_json(assets / ("preflight-receipt.json" if rc else "e2e-receipt.json"))
    if (receipt.get("schema") != ("llaminar.release-prerequisites.v1" if rc else 1) or receipt.get("complete") is not True
            or receipt.get("images_digest") != digest(pair)
            or receipt.get("manifest_digest") != digest(manifest)
            or set(receipt.get("prerequisites" if rc else "reports", {})) != set(suite.ISAS)):
        raise ValueError("published E2E receipt is incomplete or mismatched")
    if receipt.get('model_kld_required'):
        # Historical displays authenticate the original accepted report; they
        # must not retroactively apply a newer numerical policy or corpus pin.
        if set(receipt.get('model_kld_reports', {})) != set(suite.ISAS):
            raise ValueError('Published KL receipt omits an ISA')
        for isa in suite.ISAS:
            numerical = read_json(assets / f'kld-{isa.lower()}.json')
            if (numerical.get('complete') is not True or numerical.get('passed') is not True
                    or numerical.get('cpu_isa') != isa or numerical.get('image') != pair['images'][isa]['id']
                    or numerical.get('source_revision') != pair['source']['revision']
                    or digest(numerical) != receipt['model_kld_reports'][isa]):
                raise ValueError('Published KL evidence differs from its completed receipt')
    result = read_json(assets / "benchmark-results.json")
    if (result.get("source") != pair["source"] or result.get("images") != pair["images"]
            or result.get("repository", "").lower() != repository.lower()
            or result.get("branch") != pair["branch"] or result.get("passed") is not True
            or result.get("scope") != ("release-preflight-and-benchmarks" if rc else "full-http-e2e-and-benchmarks")
            or result.get("full_image_certification") is not False
            or set(result.get("variants", {})) != set(suite.ISAS)):
        raise ValueError("published benchmark result has a different image pair or scope")
    e2e, benchmarks = {}, {}
    preflight = {} if rc else None
    accuracy = coding = None
    if rc:
        accuracy,coding = validate_rc_archive(assets,pair,manifest,receipt,result)
    for isa in suite.ISAS:
        if rc:
            preflight[isa]=read_json(assets/f'production-preflight-{isa.lower()}.json')
            suite.validate_prerequisites(preflight[isa])
            if preflight[isa] != receipt['prerequisites'][isa]['report']:
                raise ValueError('published native preflight differs from its receipt')
            prior=preflight[isa]
        else:
            e2e[isa] = read_json(assets / f"e2e-{isa.lower()}.json")
            suite.validate_image_e2e(e2e[isa], manifest, pair["images"][isa]["id"])
            if digest(e2e[isa]) != receipt["reports"][isa]:
                raise ValueError(f"{isa}: E2E certificate differs from its receipt")
            prior=e2e[isa]
        report = read_json(assets / f"benchmark-{isa.lower()}.json")
        rows = report.get("cells", [])
        if (report.get("complete") is not True or report.get("passed") is not True
                or report.get("diagnostic") is not False
                or report.get("image") != pair["images"][isa]["id"]
                or report.get("source_revision") != pair["source"]["revision"]
                or report.get("manifest_digest") != digest(manifest)
                or report.get("prerequisites_digest" if rc else "e2e_report_digest") != digest(prior)
                or len(rows) != len(expected) or {row["case"] for row in rows} != set(expected)):
            raise ValueError(f"{isa}: incomplete or mismatched benchmark certificate")
        for row in rows:
            config = expected[row["case"]]["configuration"]
            if row["identity"].get("cpu_isa") != isa or row["identity"].get("configuration") != {
                    **config, "model": Path(config["model"]).name}:
                raise ValueError(f"{isa}: benchmark configuration differs from release matrix")
            for phase in ("prefill", "decode"):
                positive(row["tokens_per_second"][phase])
        variant = result["variants"][isa]
        if (variant.get("report_digest") != digest(report)
                or variant.get("prerequisites_digest" if rc else "e2e_report_digest") != digest(prior)
                or variant.get("comparisons") != report.get("comparisons")
                or variant.get("cells") != [{key: value for key, value in row.items()
                                             if key != "artifacts"} for row in rows]):
            raise ValueError(f"{isa}: compact benchmark differs from the attached certificate")
        benchmarks[isa] = report
    # Assets are copied unchanged. Check that the browser-facing SVG is an
    # actual chart before admitting the whole site for deployment.
    chart = ET.parse(assets / "benchmarks.svg").getroot()
    if chart.tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("release chart is not SVG")
    return PublishedEvidence(metadata, assets, pair, manifest, e2e, benchmarks, result, preflight, accuracy, coding)


def validate_rc_archive(assets: Path, pair: dict, manifest: dict, receipt: dict, result: dict) -> tuple[dict,dict]:
    """Check archived release phase digests without applying today's numerical budgets."""
    from release_accuracy_panels import sha
    trunk = (assets / 'release-certificate.json').exists()
    certificate = read_json(assets / ('release-certificate.json' if trunk else 'release-candidate.json'))
    numerical = read_json(assets / 'accuracy-receipt.json')
    coding = read_json(assets / 'opencode.json')
    expected_schema = 'llaminar.release-certificate.v2' if trunk else 'llaminar.release-candidate.v1'
    source_key = 'release_source' if trunk else 'rc_source'
    source_file = 'release-source.json' if trunk else 'rc-source.json'
    if (certificate.get('schema') != expected_schema or certificate.get('passed') is not True
            or certificate.get('complete') is not True or certificate.get('images_digest') != digest(pair)
            or certificate.get('manifest_digest') != digest(manifest)
            or certificate.get('preflight_receipt_digest') != digest(receipt)
            or certificate.get('accuracy_receipt_digest') != digest(numerical)
            or certificate.get('opencode_digest') != digest(coding)
            or certificate.get('benchmark_result_digest') != digest(result)
            or certificate.get(source_key) != read_json(assets / source_file)):
        raise ValueError('published release phase certificate is incomplete or mixed')
    run = read_json(assets / 'test-run.json')
    if trunk:
        if run.get('source_sha') != pair['source']['revision'] or run.get('master_sha') != certificate['release_source']['source_revision']:
            raise ValueError('published test run differs from its release source')
    else:
        if run.get('source_sha') != pair['source']['revision'] or run.get('rc_sha') != certificate['rc_source']['rc_revision']:
            raise ValueError('published test run differs from its RC source')
    suite.validate_e2e_prerequisites(receipt['prerequisites'],pair)
    if (numerical.get('complete') is not True or numerical.get('images_digest')!=digest(pair)
            or numerical.get('manifest_digest')!=digest(manifest)
            or coding.get('complete') is not True or coding.get('passed') is not True
            or coding.get('expected_jobs')!=len(manifest['cells'])
            or {(job['case'],job['cpu_isa']) for job in coding['jobs']} !=
               {(row['case'],'AVX512') for row in manifest['cells']}):
        raise ValueError('published numerical or ten-phase coding coverage is incomplete')
    panels={}
    for isa in suite.ISAS:
        panel=read_json(assets/f'accuracy-{isa.lower()}.json');panels[isa]=panel
        if (panel.get('complete') is not True or panel.get('passed') is not True
                or panel.get('runtime_image')!=pair['images'][isa]['id']
                or panel.get('cpu_isa')!=isa or panel.get('source_revision')!=pair['source']['revision']
                or panel.get('manifest_digest')!=digest(manifest) or len(panel.get('cells',[]))!=len(manifest['cells'])
                or digest(panel)!=certificate['accuracy_reports'][isa]
                or digest(panel)!=numerical['reports'][isa]
                or digest(receipt['prerequisites'][isa]['report'])!=certificate['prerequisites_reports'][isa]):
            raise ValueError('published accuracy report differs from its RC certificate')
        for name in ('accuracy-rows','accuracy-summary'):
            if sha(assets/f'{name}-{isa.lower()}.csv')!=panel['files'][name+'.csv']:
                raise ValueError('published accuracy CSV changed after certification')
    return panels,coding


def table_text(value: object) -> str:
    """Escape report labels for Markdown tables without interpreting markup."""
    return escape(str(value), quote=False).replace("|", "&#124;").replace("\n", " ")


def release_navigation(prefix: str) -> list[dict[str, str]]:
    """Keep dated and latest views on the same four public pages."""
    return [{name: f"{prefix}/{file}.md"} for name, file in (
        ("Overview", "index"), ("Release notes", "release-notes"),
        ("Test evidence", "e2e"), ("Benchmark certificate", "benchmarks"))]


def load_rc_qfn_evidence(repository: str, metadata: dict, assets: Path) -> PublishedEvidence:
    """Authenticate an archived Xeon QFN RC-promoted release (current 3-lane or legacy 2-lane)."""
    certificate = read_json(assets / "rc-certificate.json")
    source = read_json(assets / "release-source.json")
    triad = read_json(assets / "images.json")
    attached = [asset["name"] for asset in metadata["assets"]]
    lane_ids = rc_contract.archived_rc_lane_ids(attached)
    lanes = {}
    for lane_id in lane_ids:
        lanes[lane_id] = {
            "kld": read_json(assets / f"kld-{lane_id}.json"),
            "benchmark": read_json(assets / f"benchmark-{lane_id}.json"),
            "opencode": read_json(assets / f"opencode-{lane_id}.json"),
        }
    revision = certificate["source_revision"]
    tree = certificate["source_tree"]
    if (source.get("source_revision") != revision or source.get("source_tree") != tree
            or certificate.get("release_source_digest") != digest(source)):
        raise ValueError("archived RC QFN release source differs from certificate")
    rc_contract.validate_rc_certificate(
        certificate,
        repository=repository,
        revision=revision,
        tree=tree,
        triad=triad,
        lanes=lanes,
        expected_release_tag=metadata["tag_name"],
        allow_legacy_v1_benchmark=True,
        allow_legacy_two_lane=True,
    )
    chart = ET.parse(assets / "benchmarks.svg").getroot()
    if chart.tag != "{http://www.w3.org/2000/svg}svg":
        raise ValueError("release chart is not SVG")
    manifest = {"cells": [{"case": f"rc_qfn_{lane_id}"} for lane_id in lane_ids]}
    return PublishedEvidence(
        metadata=metadata,
        assets=assets,
        pair=triad,
        manifest=manifest,
        e2e={},
        benchmarks={lane_id: lanes[lane_id]["benchmark"] for lane_id in lane_ids},
        result=certificate,
        rc_qfn={"certificate": certificate, "source": source, "triad": triad, "lanes": lanes, "lane_ids": lane_ids},
    )


def render_rc_qfn_release(evidence: PublishedEvidence, destination: Path) -> None:
    """Render archived Xeon QFN KLD, benchmark, and OpenCode certification."""
    destination.mkdir(parents=True)
    shutil.copytree(evidence.assets, destination / "assets")
    tag = evidence.tag
    data = evidence.rc_qfn
    assert data is not None
    cert, triad, lanes = data["certificate"], data["triad"], data["lanes"]
    certified_lanes = tuple(lane for lane in rc_contract.RC_QFN_LANES if lane.lane_id in lanes)
    lane_summary = ", ".join(f"`{lane.display_name}`" for lane in certified_lanes)
    repository = cert["repository"]
    source = cert["source_revision"]
    base = f"https://github.com/{repository}"
    promoted = rc_contract.promoted_release_image_tags(repository, tag)
    summary = [
        f"# Llaminar {tag}", "",
        f"Published {evidence.metadata['published_at'][:10]}. [GitHub release]({base}/releases/tag/{tag}).", "",
        "## Certified QFN results", "",
        f"Promoted from RC `{cert['rc_tag']}` after all {len(certified_lanes)} Xeon hardware lanes "
        f"({lane_summary}) passed full-vocabulary PyTorch/HF KLD panels, "
        "production benchmarks, and 10-phase OpenCode stress.", "",
        "- [Release notes](release-notes.md)",
        "- [KLD & OpenCode test evidence](e2e.md)",
        "- [Benchmark certificate and chart](benchmarks.md)", "",
        "## Promoted Docker images", "",
        f"Tested source: [{source[:12]}]({base}/commit/{source}).", "",
        "| Variant | Release tag | Immutable digest |", "|---|---|---|",
    ]
    for variant in rc_contract.SHIPPING_IMAGE_VARIANTS:
        summary.append(f"| {variant} | `{promoted[variant]}` | `{triad['images'][variant]['registry_ref']}` |")
    summary += ["", "[RC certificate](assets/rc-certificate.json) · [Image triad](assets/images.json) · [Test run](assets/test-run.json)", ""]
    (destination / "index.md").write_text("\n".join(summary))
    (destination / "release-notes.md").write_text(
        escape(evidence.metadata.get("body") or "No release notes were supplied.", quote=False) + "\n"
    )
    tests = [
        f"# KLD & OpenCode evidence · {tag}", "",
        "| Lane | Quant | KLD Prefill (mean / max) | KLD Decode (mean / max) | Reset Replay | OpenCode 10-Phase |",
        "|---|---|---|---|---|---|",
    ]
    for lane in certified_lanes:
        kld = lanes[lane.lane_id]["kld"]
        pf, dec = kld["summary"]["prefill"], kld["summary"]["decode"]
        tests.append(
            f"| {table_text(lane.display_name)} | `{lane.quant_name}` "
            f"| `{pf['mean_kl_nats']:.6f}` / `{pf['max_kl_nats']:.6f}` "
            f"| `{dec['mean_kl_nats']:.6f}` / `{dec['max_kl_nats']:.6f}` "
            "| Byte-identical | Passed |"
        )
    tests.append("")
    for lane in certified_lanes:
        lid = lane.lane_id
        tests.append(
            f"- **{table_text(lane.display_name)}**: "
            f"[KLD JSON](assets/kld-{lid}.json), [KLD rows CSV](assets/kld-{lid}-rows.csv), "
            f"[KLD summary CSV](assets/kld-{lid}-summary.csv), [OpenCode proof](assets/opencode-{lid}.json)"
        )
    tests.append("")
    (destination / "e2e.md").write_text("\n".join(tests))
    bench_lines = [
        f"# Benchmark evidence · {tag}", "",
        "![Certified QFN prefill and decode throughput](assets/benchmarks.svg)", "",
        "| Lane | Quant | Prefill · MTP Off (tok/s) | Decode · MTP Off (tok/s) | Decode · Dynamic MTP Prose (tok/s) | Decode · Dynamic MTP Code (tok/s) | Report |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for lane in certified_lanes:
        lid = lane.lane_id
        rates = rc_contract.benchmark_summary_rates(lanes[lid]["benchmark"])
        def _fmt(v: float | None) -> str:
            return f"{v:,.1f}" if v is not None else "—"
        bench_lines.append(
            f"| {table_text(lane.display_name)} | `{lane.quant_name}` "
            f"| {_fmt(rates['prefill'])} | {_fmt(rates['decode_mtp_off'])} "
            f"| {_fmt(rates['decode_mtp_dynamic_prose'])} | {_fmt(rates['decode_mtp_dynamic_code'])} "
            f"| [benchmark-{lid}.json](assets/benchmark-{lid}.json) |"
        )
    bench_lines.extend([
        "",
        "_Benchmarks report median tok/s of 3 measured runs (1 warmup, 256 decode tokens, greedy `temp=0`) "
        "on realistic non-repetitive prose (437 tok) and C++20 code (743 tok) prompts._",
        "",
    ])
    (destination / "benchmarks.md").write_text("\n".join(bench_lines))


def render_release(evidence: PublishedEvidence, destination: Path) -> None:
    """Project all cells and both ISAs; preserve original report downloads."""
    if evidence.rc_qfn is not None:
        return render_rc_qfn_release(evidence, destination)
    if evidence.preflight is not None:
        return render_rc_release(evidence,destination)
    destination.mkdir(parents=True)
    shutil.copytree(evidence.assets, destination / "assets")
    tag = evidence.tag
    repository = evidence.pair["repository"]
    source = evidence.pair["source"]["revision"]
    count = len(evidence.manifest["cells"])
    base = f"https://github.com/{repository}"
    summary = [f"# Llaminar {tag}", "",
        f"Published {evidence.metadata['published_at'][:10]}. "
        f"[GitHub release]({base}/releases/tag/{tag}).", "",
        "## Certified results", "",
        f"All **{count} configurations** passed the full HTTP end-to-end suite and "
        "benchmarks on **both AVX512 and AVX2** images.", "",
        "- [Release notes](release-notes.md)",
        "- [E2E test certificate](e2e.md)",
        "- [Benchmark certificate and chart](benchmarks.md)", "",
        "The scope of these certificates is the published HTTP E2E and benchmark "
        "matrix. The pages display the original reports; building this site does "
        "not run tests or issue new certification.", "",
        "## Exact images", "", f"Tested source: [{source[:12]}]({base}/commit/{source}).", "",
        "| CPU build | Immutable image |", "|---|---|"]
    for isa in suite.ISAS:
        summary.append(f"| {isa} | `{evidence.pair['images'][isa]['registry_ref']}` |")
    summary += ["", "[Image identities](assets/image-pair.json) · "
                "[Complete test matrix](assets/matrix.json)", ""]
    (destination / "index.md").write_text("\n".join(summary))
    # Escape raw HTML in commit-derived release notes. Markdown headings and
    # ordinary links are retained; source text cannot insert HTML elements.
    notes = escape(evidence.metadata.get("body") or "No release notes were supplied.", quote=False)
    (destination / "release-notes.md").write_text(notes + "\n")
    e2e_lines = [f"# E2E certificate · {tag}", "",
        "Every configuration below passed the published HTTP server suite on both "
        "CPU builds. Download the original certificates for individual checks and diagnostics.", "",
        "[AVX512 certificate](assets/e2e-avx512.json) · "
        "[AVX2 certificate](assets/e2e-avx2.json) · "
        "[Pair receipt](assets/e2e-receipt.json)", "",
        "| Model | Configuration | AVX512 | AVX2 |", "|---|---|---|---|"]
    benchmark_lines = [f"# Benchmark certificate · {tag}", "",
        "Both images passed their complete HTTP E2E suites before benchmarking. "
        "Prefill measures reading the prompt; decode measures generating the answer. "
        "Rates are tokens per second, with higher values indicating faster inference.", "",
        "![Certified prefill and decode results](assets/benchmarks.svg)", "",
        "Each chart row uses its own AVX512 result as the reference. Compare "
        "printed token rates across configurations, rather than bar lengths.", "",
        "[AVX512 certificate](assets/benchmark-avx512.json) · "
        "[AVX2 certificate](assets/benchmark-avx2.json) · "
        "[Combined results](assets/benchmark-results.json) · [SVG chart](assets/benchmarks.svg)", "",
        "| Model / configuration | AVX512 prefill | AVX512 decode | AVX2 prefill | AVX2 decode |",
        "|---|---:|---:|---:|---:|"]
    measured = {isa: {row["case"]: row for row in evidence.benchmarks[isa]["cells"]}
                for isa in suite.ISAS}
    for cell in evidence.manifest["cells"]:
        config = cell["configuration"]
        model = table_text(Path(config["model"]).name.removesuffix(".gguf"))
        topology = table_text(topology_label(config))
        e2e_lines.append(f"| {model} | {topology} | Passed | Passed |")
        rates = [f"{measured[isa][cell['case']]['tokens_per_second'][phase]:,.1f}"
                 for isa in suite.ISAS for phase in ("prefill", "decode")]
        benchmark_lines.append(f"| {model} / {topology} | " + " | ".join(rates) + " |")
    (destination / "e2e.md").write_text("\n".join(e2e_lines) + "\n")
    (destination / "benchmarks.md").write_text("\n".join(benchmark_lines) + "\n")


def render_rc_release(evidence: PublishedEvidence, destination: Path) -> None:
    """Render actual preflight/numerical/coding evidence with no HTTP pass claim."""
    destination.mkdir(parents=True)
    shutil.copytree(evidence.assets,destination/'assets')
    tag=evidence.tag
    summary=[f'# Llaminar {tag}','',
        f"All **{len(evidence.manifest['cells'])} blessed configurations** passed numerical panels and benchmarks on AVX512 and AVX2.",
        'Complete Unit/production preflight passed on both images. Each configuration completed one ten-phase OpenCode session on AVX512.','',
        '- [Release notes](release-notes.md)','- [Test and accuracy evidence](e2e.md)',
        '- [Benchmark evidence](benchmarks.md)','',
        '[Frozen RC proof](assets/release-candidate.json) · [Test run](assets/test-run.json)',
        '[Exact images](assets/image-pair.json) · [Blessed matrix](assets/matrix.json)','']
    (destination/'index.md').write_text('\n'.join(summary))
    (destination/'release-notes.md').write_text(escape(evidence.metadata.get('body') or '',quote=False)+'\n')
    tests=[f'# Release test evidence · {tag}','','Full Unit and production preflight, frozen-history numerical panels, and six ten-phase OpenCode sessions.','']
    for isa in suite.ISAS:
        suffix=isa.lower()
        tests.append(f'- {isa}: [preflight](assets/production-preflight-{suffix}.json), '
            f'[accuracy rows](assets/accuracy-rows-{suffix}.csv), [accuracy summaries](assets/accuracy-summary-{suffix}.csv), '
            f'[full compact numerical proof](assets/accuracy-evidence-{suffix}.zip).')
    tests.extend(['','[OpenCode proof](assets/opencode.json)',''])
    (destination/'e2e.md').write_text('\n'.join(tests))
    lines=[f'# Benchmark evidence · {tag}','','![Prefill and decode](assets/benchmarks.svg)','',
           '| Configuration | AVX512 prefill | AVX512 decode | AVX2 prefill | AVX2 decode |','|---|---:|---:|---:|---:|']
    measured={isa:{row['case']:row for row in evidence.benchmarks[isa]['cells']} for isa in suite.ISAS}
    for row in evidence.manifest['cells']:
        rates=[f"{measured[isa][row['case']]['tokens_per_second'][phase]:,.1f}" for isa in suite.ISAS for phase in ('prefill','decode')]
        lines.append('| '+table_text(row['case'])+' | '+' | '.join(rates)+' |')
    (destination/'benchmarks.md').write_text('\n'.join(lines)+'\n')


def prepare_docs(repository: str, output: Path, source: Path = ROOT / "docs/public") -> list[dict]:
    """Stage authored pages plus the full archive, then select the latest view."""
    if (source / "releases").exists():
        raise ValueError("docs/public/releases is generated; keep authored pages outside it")
    content = output / "docs"
    shutil.copytree(source, content)
    metadata, latest = published_releases(repository)
    archive = content / "releases"
    archive.mkdir()
    listing = ["# Releases", "", "Each dated release retains its original notes, "
        "Release test evidence, numerical accuracy panels, benchmark certificates, and image identities.", ""]
    navigation = [{"Archive": "releases/index.md"}]
    if latest:
        listing += [f"[Latest release: {latest}](latest/index.md)", "",
                    "| Release | Published | Configurations per CPU build |",
                    "|---|---|---:|"]
        navigation.insert(0, {"Latest": release_navigation("releases/latest")})
    else:
        listing.append("No dated releases have been published yet.")
    for record in metadata:
        tag = record["tag_name"]
        assets = output / "downloads" / tag
        download_assets(repository, record, assets)
        evidence = load_evidence(repository, record, assets)
        render_release(evidence, archive / tag)
        navigation.append({tag: release_navigation(f"releases/{tag}")})
        listing.append(f"| [{tag}]({tag}/index.md) | {record['published_at'][:10]} | "
                       f"{len(evidence.manifest['cells'])} |")
        if tag == latest:
            # Copy only the already-admitted release. An unrelated benchmark
            # publication can never advance the stable README image URL.
            shutil.copytree(archive / tag, archive / "latest")
        print(f"[public-docs] {tag}: both ISA certificates admitted", flush=True)
    (archive / "index.md").write_text("\n".join(listing) + "\n")
    write_json(output / "publication.json", {
        "schema": 1, "repository": repository, "latest": latest,
        "releases": [{"tag": row["tag_name"], "id": row["id"],
                      "published_at": row["published_at"]} for row in metadata]})
    return navigation


def main(argv: list[str] | None = None) -> int:
    """Build a fresh Pages artifact locally or in the lightweight docs job."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", default="Llaminar/llaminar")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--site-url", default="https://llaminar.github.io/llaminar/")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repository):
        parser.error("--repository requires OWNER/REPO")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    nav = prepare_docs(args.repository, output)
    # Import site tooling only during an actual build. The canonical model-free
    # tests need no MkDocs install, credentials, network, or release downloads.
    from mkdocs.config import load_config
    from mkdocs.commands.build import build
    config = load_config(str(ROOT / "mkdocs.public.yml"),
                         docs_dir=str(output / "docs"), site_dir=str(output / "site"),
                         site_url=args.site_url.rstrip("/") + "/", strict=True)
    config["nav"].append({"Releases": nav})
    build(config)
    print(f"[public-docs] site: {output / 'site'}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, OSError, ET.ParseError, subprocess.SubprocessError) as error:
        print(f"[public-docs] ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)

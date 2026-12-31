/**
 * @file Test__CPUBatchedVerifierPlans.cpp
 * @brief Prove compact GDN and short-conv owners join atomic CPU publication.
 *
 * Real grouped CPU kernels materialize their sole request banks. Stages borrow
 * those native addresses and stage-specific capture workspaces for planning.
 * GDN publishes the full checkpoint/history encoding while convolution copies
 * its native snapshots. Independent serial GDN calls are only the test oracle;
 * publication itself performs no recurrence or model execution.
 */
#include "../../../utils/HostNUMANodes.h"
#include "backends/BackendManager.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/mtp/MTPSpecStatePublisher.h"
#include "kernels/cpu/gdn/CPUGatedDeltaNet.h"
#include "kernels/cpu/gdn/CPUShortConvolution.h"
#include "fixtures/CPUGDNStateTestUtils.h"
#include "utils/OpenMPUtils.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <vector>
using namespace llaminar2;

/** @test Mixed compact/copy plans validate every request before either stage writes. */
TEST(CPUBatchedVerifierPlans, CompactGDNAndConvolutionBanksUseValidatedPlans)
{
    llaminar::v2::ThreadCountGuard threads(1);
    if(!hasCPUBackend())initCPUBackend(llaminar2::test::hostLastNUMANode());
    constexpr int requests=3,stride=3,rows=requests*stride,elements=4;
    const CPUGDNStateLayout layout(1,2,2);
    const std::vector<int> live{3,0,2};
    CPUGatedDeltaNet gdn;CPUShortConvolution convolution;
    auto gdnPublic=encodeCPUGDNTestState({1,2,3,4},1,2,2);
    std::array<float,elements> convPublic{5,6,7,8};
    const auto gdnInitial=gdnPublic;
    GDNRecurrenceStage::Params gp;
    gp.device_id=DeviceId::cpu();gp.seq_len=rows;gp.request_count=requests;gp.request_seq_len=stride;
    gp.request_seq_lens_host=&live;gp.n_heads=1;gp.n_k_heads=1;gp.d_k=2;gp.d_v=2;
    gp.layer_idx=0;gp.verifier_state_capture_rows=rows;gp.recurrence_state=gdnPublic.data();gp.kernel=&gdn;
    ShortConv1dStage::Params cp;
    cp.device_id=DeviceId::cpu();cp.seq_len=rows;cp.request_count=requests;cp.request_seq_len=stride;
    cp.request_seq_lens_host=&live;cp.channels=4;cp.kernel_size=2;cp.layer_idx=1;
    cp.verifier_state_capture_rows=rows;cp.conv_state=convPublic.data();cp.kernel=&convolution;
    // Workspace ownership outlives each stage's retained binding on every exit.
    std::unique_ptr<DeviceWorkspaceManager> gw,cw;
    GDNRecurrenceStage gdnStage(gp);ShortConv1dStage convStage(cp);
    auto gr=gdnStage.getWorkspaceRequirements(rows),cr=convStage.getWorkspaceRequirements(rows);
    gw=std::make_unique<DeviceWorkspaceManager>(DeviceId::cpu(),gr.total_bytes_with_alignment()+1024);
    cw=std::make_unique<DeviceWorkspaceManager>(DeviceId::cpu(),cr.total_bytes_with_alignment()+1024);
    ASSERT_TRUE(gw->allocate(gr));ASSERT_TRUE(cw->allocate(cr));
    gdnStage.bindWorkspace(gw.get());convStage.bindWorkspace(cw.get());
    std::vector<float> q(rows*2,0.0f),v(rows*2,0.0f),alpha(rows,0.0f),beta(rows,0.0f),gout(rows*2);
    for(size_t i=0;i<q.size();++i) {
        q[i]=static_cast<float>(static_cast<int>(i%7)-3)/16.0f;
        v[i]=static_cast<float>(static_cast<int>(i%5)-2)/32.0f;
    }
    float aLog=0.0f,bias=0.0f;
    ASSERT_TRUE(gdn.chunkForwardBatchedRequestsWithHostSeqLens(q.data(),q.data(),v.data(),alpha.data(),beta.data(),
        &aLog,&bias,gout.data(),gdnPublic.data(),rows,requests,stride,1,2,2,64,true,live.data()));
    std::vector<float> input(rows*4,0.0f),weight(4*2,1.0f),cout(rows*4);
    ASSERT_TRUE(convolution.forwardBatchedRequestsWithHostSeqLens(input.data(),weight.data(),nullptr,
        cout.data(),convPublic.data(),rows,requests,stride,4,2,live.data(),false));
    auto gbank=gdn.cpuRequestStateBankView(),cbank=convolution.cpuRequestStateBankView();
    ASSERT_TRUE(gbank.contains(requests,layout.floats()));ASSERT_TRUE(cbank.contains(requests,elements));
    float *gslots=nullptr,*cslots=nullptr;
    for(const auto &b:gr.buffers)if(b.name.find("speculative_state_slots")!=std::string::npos)
        gslots=static_cast<float *>(gw->getBuffer(b.name));
    for(const auto &b:cr.buffers)if(b.name.find("speculative_state_slots")!=std::string::npos)
        cslots=static_cast<float *>(cw->getBuffer(b.name));
    ASSERT_NE(gslots,nullptr);ASSERT_NE(cslots,nullptr);
    const size_t gslotCount=requests*CPUSharedGDNSnapshots::headFloats(layout,stride);
    const std::vector<float> gslotsOriginal(gslots,gslots+gslotCount),
        cslotsOriginal(cslots,cslots+rows*elements);
    const auto gpOriginal=gdnPublic;
    const auto cpOriginal=convPublic;
    const std::vector<float> gbOriginal(gbank.storage.begin(),gbank.storage.end()),
        cbOriginal(cbank.storage.begin(),cbank.storage.end());
    // Serial decode independently supplies complete accepted checkpoint/history
    // bytes; an empty request preserves its original native bank.
    std::array<std::vector<float>,requests> expected;
    const std::array<int,requests> accepted{1,0,2};
    for(int request=0;request<requests;++request) {
        expected[request]=request==0?gdnInitial:std::vector<float>(layout.floats(),0.0f);
        CPUGatedDeltaNet serial;
        std::array<float,2> output;
        for(int row=0;row<accepted[request];++row) {
            const int flat=request*stride+row;
            ASSERT_TRUE(serial.recurrent_step(q.data()+flat*2,q.data()+flat*2,v.data()+flat*2,
                alpha.data()+flat,beta.data()+flat,&aLog,&bias,output.data(),expected[request].data(),1,2,2,true));
        }
    }
    MTPSpecStepPlanBatch batch;batch.ok=true;batch.request_count=requests;
    for(int r=0;r<requests;++r)batch.steps.push_back({.request_index=r,.draft_count=2,.target_rows=stride,.accepted_count=accepted[r]});
    const int invalid[requests]{0,-1,8};
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(batch,invalid,{&gdnStage,&convStage},DeviceId::cpu(),nullptr,true);
    EXPECT_FALSE(result.ok);EXPECT_EQ(gdnPublic,gpOriginal);EXPECT_EQ(convPublic,cpOriginal);
    EXPECT_TRUE(std::equal(gbank.storage.begin(),gbank.storage.end(),gbOriginal.begin()));
    EXPECT_TRUE(std::equal(cbank.storage.begin(),cbank.storage.end(),cbOriginal.begin()));
    EXPECT_EQ(std::memcmp(gslots,gslotsOriginal.data(),gslotCount*sizeof(float)),0);
    EXPECT_EQ(std::memcmp(cslots,cslotsOriginal.data(),rows*elements*sizeof(float)),0);
    const int valid[requests]{0,-1,7};
    result=publishAcceptedMTPSpecStateFromVerifierRows(batch,valid,{&gdnStage,&convStage},DeviceId::cpu(),nullptr,true);
    ASSERT_TRUE(result.ok)<<result.error;
    EXPECT_EQ(std::memcmp(gdnPublic.data(),expected[0].data(),layout.floats()*sizeof(float)),0);
    for(int request=0;request<requests;++request)
        EXPECT_EQ(std::memcmp(gbank.storage.data()+request*layout.floats(),expected[request].data(),
            layout.floats()*sizeof(float)),0)<<"request "<<request;
    for(int d=0;d<elements;++d) {
        EXPECT_EQ(convPublic[d],cslots[d]);
        EXPECT_EQ(cbank.storage[d],cslots[d]);
        EXPECT_EQ(cbank.storage[elements+d],cbOriginal[elements+d]);
        EXPECT_EQ(cbank.storage[2*elements+d],cslots[7*elements+d]);
    }
    EXPECT_EQ(std::memcmp(gslots,gslotsOriginal.data(),gslotCount*sizeof(float)),0);
    EXPECT_EQ(std::memcmp(cslots,cslotsOriginal.data(),rows*elements*sizeof(float)),0);
}

/**
 * @test A verifier over serving seats reads the state of every seat, keeps the states after its rows, and
 * settles each request at its own row. Everything equals the seats advanced one row after the other.
 */
TEST(CPUBatchedVerifierPlans, ServingSeatsKeepTheirStateUntilTheRoundSettles)
{
    if(!hasCPUBackend())initCPUBackend(llaminar2::test::hostLastNUMANode());
    constexpr int requests=3,stride=4,rows=requests*stride,heads=2,dk=4,dv=4,channels=5,kernel=4,warm=3;
    const CPUGDNStateLayout layout(heads,dk,dv);
    const std::vector<int> live(requests,stride);
    const std::array<int,requests> accepted{1,4,2};
    const auto noise=[](std::size_t count,unsigned seed) {
        std::vector<float> values(count);
        for(auto &value:values){seed=1664525u*seed+1013904223u;value=static_cast<float>(seed>>20)/2048.0f-1.0f;}
        return values;
    };
    const auto q=noise(rows*heads*dk,1),k=noise(rows*heads*dk,2),v=noise(rows*heads*dv,3),alpha=noise(rows*heads,4),
        beta=noise(rows*heads,5),input=noise(rows*channels,6),weight=noise(channels*kernel,7);
    const std::vector<float> decay(heads,-0.5f),bias(heads,0.1f);
    CPUGatedDeltaNet gdn;CPUShortConvolution convolution;
    const auto gdnRow=[&](std::vector<float> &state,int row,float *out) {
        return gdn.recurrent_step(q.data()+row*heads*dk,k.data()+row*heads*dk,v.data()+row*heads*dv,alpha.data()+row*heads,
            beta.data()+row*heads,decay.data(),bias.data(),out,state.data(),heads,dk,dv,true);
    };
    const auto convRow=[&](std::vector<float> &state,int row,float *out) {
        return convolution.forward(input.data()+row*channels,weight.data(),nullptr,out,state.data(),1,channels,kernel,true);
    };
    // Seats with a history, and what serial decode makes of them.
    std::array<std::vector<float>,requests> gdnSeat,convSeat,gdnWant,convWant;
    std::vector<float> gdnOut(rows*heads*dv),convOut(rows*channels),ignored(std::max(heads*dv,channels));
    for(int r=0;r<requests;++r) {
        gdnSeat[r].assign(layout.floats(),0.0f);convSeat[r].assign(channels*(kernel-1),0.0f);
        for(int row=0;row<warm+r;++row) {
            ASSERT_TRUE(gdnRow(gdnSeat[r],(r*5+row)%rows,ignored.data()));
            ASSERT_TRUE(convRow(convSeat[r],(r*7+row)%rows,ignored.data()));
        }
        auto g=gdnSeat[r],c=convSeat[r];
        for(int row=0;row<stride;++row) {
            const int flat=r*stride+row;
            ASSERT_TRUE(gdnRow(g,flat,gdnOut.data()+flat*heads*dv));
            ASSERT_TRUE(convRow(c,flat,convOut.data()+flat*channels));
            if(row+1==accepted[r]){gdnWant[r]=g;convWant[r]=c;}
        }
    }
    const auto gdnBefore=gdnSeat,convBefore=convSeat;
    const std::vector<float *> gdnSeats{gdnSeat[0].data(),gdnSeat[1].data(),gdnSeat[2].data()},
        convSeats{convSeat[0].data(),convSeat[1].data(),convSeat[2].data()};
    GDNRecurrenceStage::Params gp;
    gp.device_id=DeviceId::cpu();gp.seq_len=rows;gp.request_count=requests;gp.request_seq_len=stride;gp.request_seq_lens_host=&live;
    gp.n_heads=heads;gp.n_k_heads=heads;gp.d_k=dk;gp.d_v=dv;gp.layer_idx=0;gp.verifier_state_capture_rows=rows;
    gp.recurrence_state=gdnSeats[0];gp.kernel=&gdn;gp.serving_row_states=&gdnSeats;
    ShortConv1dStage::Params cp;
    cp.device_id=DeviceId::cpu();cp.seq_len=rows;cp.request_count=requests;cp.request_seq_len=stride;cp.request_seq_lens_host=&live;
    cp.channels=channels;cp.kernel_size=kernel;cp.layer_idx=1;cp.verifier_state_capture_rows=rows;
    cp.conv_state=convSeats[0];cp.kernel=&convolution;cp.serving_row_states=&convSeats;
    std::unique_ptr<DeviceWorkspaceManager> gw,cw;
    GDNRecurrenceStage gdnStage(gp);ShortConv1dStage convStage(cp);
    const auto gr=gdnStage.getWorkspaceRequirements(rows),cr=convStage.getWorkspaceRequirements(rows);
    gw=std::make_unique<DeviceWorkspaceManager>(DeviceId::cpu(),gr.total_bytes_with_alignment()+1024);
    cw=std::make_unique<DeviceWorkspaceManager>(DeviceId::cpu(),cr.total_bytes_with_alignment()+1024);
    ASSERT_TRUE(gw->allocate(gr));ASSERT_TRUE(cw->allocate(cr));
    gdnStage.bindWorkspace(gw.get());convStage.bindWorkspace(cw.get());
    ASSERT_TRUE(gdn.bindServingRowStates(&gdnSeats));ASSERT_TRUE(convolution.bindServingRowStates(&convSeats));
    std::vector<float> gout(rows*heads*dv),cout(rows*channels);
    ASSERT_TRUE(gdn.chunkForwardBatchedRequestsWithHostSeqLens(q.data(),k.data(),v.data(),alpha.data(),beta.data(),decay.data(),
        bias.data(),gout.data(),gdnSeats[0],rows,requests,stride,heads,dk,dv,64,true,live.data()));
    ASSERT_TRUE(convolution.forwardBatchedRequestsWithHostSeqLens(input.data(),weight.data(),nullptr,cout.data(),convSeats[0],
        rows,requests,stride,channels,kernel,live.data(),true));
    (void)gdn.bindServingRowStates(nullptr);(void)convolution.bindServingRowStates(nullptr);
    EXPECT_EQ(std::memcmp(gout.data(),gdnOut.data(),gout.size()*sizeof(float)),0);
    EXPECT_EQ(std::memcmp(cout.data(),convOut.data(),cout.size()*sizeof(float)),0);
    EXPECT_EQ(gdnSeat,gdnBefore)<<"rows that may be rejected do not advance a seat";
    EXPECT_EQ(convSeat,convBefore);
    MTPSpecStepPlanBatch batch;batch.ok=true;batch.request_count=requests;
    std::array<int,requests> last{};
    for(int r=0;r<requests;++r) {
        batch.steps.push_back({.request_index=r,.draft_count=stride,.target_rows=stride+1,.accepted_count=accepted[r]});
        last[r]=r*stride+accepted[r]-1;
    }
    auto foreign=last;foreign[1]=0;
    EXPECT_FALSE(publishAcceptedMTPSpecStateFromVerifierRows(batch,foreign.data(),{&gdnStage,&convStage},DeviceId::cpu(),nullptr,true).ok);
    EXPECT_EQ(gdnSeat,gdnBefore)<<"a wrong row of one request changes no seat";
    const auto result=publishAcceptedMTPSpecStateFromVerifierRows(batch,last.data(),{&gdnStage,&convStage},DeviceId::cpu(),nullptr,true);
    ASSERT_TRUE(result.ok)<<result.error;
    for(int r=0;r<requests;++r) {
        EXPECT_EQ(std::memcmp(gdnSeat[r].data(),gdnWant[r].data(),gdnWant[r].size()*sizeof(float)),0)<<"request "<<r;
        EXPECT_EQ(std::memcmp(convSeat[r].data(),convWant[r].data(),convWant[r].size()*sizeof(float)),0)<<"request "<<r;
    }
}

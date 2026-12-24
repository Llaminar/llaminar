"""Guard the grouped post ticket's shared mbarrier lifetime (PTX ISA 9.0 §9.7.13.15)."""
from pathlib import Path
import re
import unittest


TILE = (Path(__file__).resolve().parents[4] / 'src/v2/kernels/cuda/deepseek4'
        / 'CUDADeepSeekV4GroupedBF16Tile.cuh')


def compact(source):
    return re.sub(r'\s+', '', re.sub(r'//[^\n]*|/\*.*?\*/', '', source, flags=re.S))


class GroupedBarrierLifetime(unittest.TestCase):
    def setUp(self):
        self.source = compact(TILE.read_text(encoding='utf-8'))
        self.loop, self.project = self.source.split('voidrunStages(Bank&bank,', 1)[1].split('voidproject(Bank&bank,', 1)

    def ordered(self, text, *steps):
        pos = 0
        for step in steps:
            index = text.find(step, pos)
            self.assertNotEqual(index, -1, f'missing or out of order: {step}')
            pos = index + len(step)

    def test_retire_both_slots_between_cta_joins(self):
        self.assertIn('voidbarrierInvalidate(std::uint64_t&barrier){asmvolatile('
                      '"mbarrier.inval.shared::cta.b64[%0];"', self.source)
        # Every warpgroup, including the decode-only groups, must join before
        # the elected lane invalidates both pairs, even for one-panel tickets.
        self.assertTrue(self.loop.endswith('__syncthreads();}template<boolGateUp>__device____forceinline__'))
        for field in ('arrived', 'packedArrived'):
            with self.subTest(field=field):
                self.assertEqual(self.project.count(f'barrierInvalidate(bank.{field}['), 2)
                self.ordered(self.project, f'barrierInit(bank.{field}[0],', f'barrierInit(bank.{field}[1],',
                             'fence.mbarrier_init.release.cluster;', '__syncthreads();',
                             'if(consumer)runStages<GateUp,true>', 'elserunStages<GateUp,false>',
                             'if(threadIdx.x==0u){' + f'barrierInvalidate(bank.{field}[0]);'
                             f'barrierInvalidate(bank.{field}[1]);' + '}__syncthreads();')

    def test_release_wait_before_slot_reuse(self):
        # There is no independent producer warp. All decoders must have read
        # packed(k), and all consumers retired WGMMA(k-1), at the same CTA join.
        # Only then can A(k+1) and packed(k+2) write the retired slots.
        self.ordered(self.loop,
                     'barrierWait(bank.packedArrived[k&1],static_cast<unsigned>(k>>1)&1u);',
                     'decodeStage(s);', 'ifconstexpr(Consumer){if(k)retireFour(acc);}',
                     'if(threadIdx.x==0u)barrierWait(bank.arrived[k&1],static_cast<unsigned>(k>>1)&1u);',
                     'fence.proxy.async.shared::cta;', '__syncthreads();',
                     'ifconstexpr(Consumer)commitFour(mma,thr,acc,s,panel);',
                     'requestLoads<GateUp>(bank,p,k+1,k+2,stages,active);',
                     'ifconstexpr(Consumer)retireFour(acc);', '__syncthreads();', 'parkFragment(')
        self.assertIn('warpgroup_wait<0>();warpgroup_fence_operand(acc);', self.source)
        self.assertEqual(self.loop.count('requestLoads<'), 1)
        # Whichever thread issues first, one arrival per phase carries every expected byte.
        self.assertEqual(self.source.count('mbarrier.arrive.expect_tx.shared::cta.b64'), 2)


if __name__ == '__main__':
    unittest.main()

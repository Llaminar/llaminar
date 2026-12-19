"""Guard the persistent BF16 ticket's shared mbarrier lifetime (PTX ISA 9.0 §9.7.13.15)."""
from pathlib import Path
import re
import unittest


TILE = (Path(__file__).resolve().parents[4] / 'src/v2/kernels/cuda/deepseek4'
        / 'CUDADeepSeekV4GroupedBF16Tile.cuh')


def compact(source):
    return re.sub(r'\s+', '', re.sub(r'//[^\n]*|/\*.*?\*/', '', source, flags=re.S))


class GroupedBarrierLifetime(unittest.TestCase):
    def test_retire_both_slots_between_cta_joins(self):
        source = compact(TILE.read_text(encoding='utf-8'))
        self.assertIn('voidbarrierInvalidate(std::uint64_t&barrier){asmvolatile('
                      '"mbarrier.inval.shared::cta.b64[%0];"', source)
        project = source.split('voidproject(Bank&bank,', 1)[1]
        # A CTA rendezvous alone does not end a barrier's lifetime. Even an
        # initialized but unused slot must be retired before the next ticket.
        self.assertIn('barrierInit(bank.ready[slot],1);barrierInit(bank.release[slot],active);', project)
        self.assertRegex(project, r'consume<GateUp>\([^;]+;__syncthreads\(\);'
                         r'if\(threadIdx.x==0u?\)\{(?:#pragmaunroll)?'
                         r'for\(unsignedslot=0u?;slot<2u?;\+\+slot\)\{'
                         r'barrierInvalidate\(bank.ready\[slot\]\);'
                         r'barrierInvalidate\(bank.release\[slot\]\);\}\}'
                         r'__syncthreads\(\);\}')

    def test_release_wait_before_slot_reuse(self):
        source = compact(TILE.read_text(encoding='utf-8'))
        producer = source.split('voidproduce(Bank&bank,', 1)[1].split('voidconsume(', 1)[0]
        # Only nonterminal reuse requires a successful prior release wait.
        self.assertIn('if(k>=2)barrierWait(bank.release[slot],((k>>1)&1u)^1u);', producer)


if __name__ == '__main__':
    unittest.main()

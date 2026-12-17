/*
 * Place GPU device fatbin payload sections after .bss so host .text and
 * .rodata remain contiguous well within the +/-2 GiB R_X86_64_PC32 small
 * code-model displacement bound even when multi-architecture CUDA + ROCm
 * Integration builds embed >2 GiB of device fatbins in libllaminar2_core.so.
 *
 * Fatbin registration descriptors (.hipFatBinSegment, .nvFatBinSegment) stay
 * in the default data segment and reference these payloads exclusively via
 * 64-bit relocations (R_X86_64_64 / R_X86_64_RELATIVE).
 */
SECTIONS {
    . = ALIGN(4096);
    .hip_fatbin : { *(.hip_fatbin) }
    .nv_fatbin  : { *(.nv_fatbin) }
    __nv_relfatbin : { *(__nv_relfatbin) }
}
INSERT AFTER .bss;

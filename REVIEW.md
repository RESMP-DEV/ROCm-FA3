<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/ROCm-FA3

## What matters

- Review RESMP-DEV/ROCm-FA3 as the source of truth for FlashAttention on AMD ROCm (MI300X) with a CK backend and a Triton backend.
- A change to the Triton path keeps the pinned Triton `3.5.1` and the AMD Triton environment flags.
- A change to backend selection keeps CK as the default ROCm backend and Triton behind `FLASH_ATTENTION_TRITON_AMD_ENABLE`.

## Blocking

- A change that sets `FLASH_ATTENTION_TRITON_AMD_ENABLE` on the default CK build.
- A change that moves the pinned Triton `3.5.1` without re-running both validation scripts.
- A change that removes `test_fa3.py` or `prove_fa3_mi300x.py`.

## Accepted

- Intentional: the Triton backend is enabled by exporting `FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"` before install; the CK build omits it.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `python test_fa3.py` passes on the change, with its exit code in the PR body.
- `python prove_fa3_mi300x.py` prints the backend and device proof and runs a forward pass.

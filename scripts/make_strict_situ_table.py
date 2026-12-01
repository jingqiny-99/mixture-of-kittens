"""Embed the three FP32 elementary function values of ERNIE's BF16 SiTU on SM103."""
from pathlib import Path
import hashlib
import sys

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def materialize(out, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = i.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(out + i, libdevice.tanh(x * 0.25))
    tl.store(out + 65536 + i, libdevice.tanh(x * 0.04))
    tl.store(out + 131072 + i, libdevice.div_rn(1.0, 1.0 + libdevice.exp(-x)))


def main():
    dest = Path(sys.argv[1])
    assert torch.cuda.get_device_capability() == (10, 3), "generate the oracle table on GB300"
    table = torch.empty(3 * 65536, dtype=torch.float32, device="cuda")
    materialize[(256,)](table, 256)
    values = table.cpu().numpy().view("uint32")
    assert values[0] == values[65536] == 0 and values[131072] == 0x3f000000
    print("table-bytes", values.nbytes, "table-sha256", hashlib.sha256(values.tobytes()).hexdigest(), flush=True)
    with dest.open("w") as out:
        for start in range(0, len(values), 12):
            out.write(", ".join(f"0x{x:08x}u" for x in values[start:start + 12]) + ",\n")


if __name__ == "__main__":
    main()

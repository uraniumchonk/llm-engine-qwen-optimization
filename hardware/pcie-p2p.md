# PCIe peer-to-peer on GeForce RTX 3090 without NVLink

Our RTX 3090 cards have no NVLink bridge, and they still run peer-to-peer (P2P) at about
26 GB/s per direction. Our patched stacks in this repo ran with P2P on; the Qwen4-35B-A3B
baseline arms that ran with P2P off say so in their rows. This page covers how
our cards get P2P, what it is worth in serving, how to check your own machine, and the traps we
hit. Dates are when we measured. The machine had four RTX 3090 on 2026-09-16; on 2026-12-05 it
has three and serves on two.

**Assume you do not know.** "No NVLink" is a different statement from "no P2P". On our rig P2P
runs over PCIe. If an agent turned P2P or custom all-reduce off because the cards have no
NVLink, measure your machine first (see "Check your machine" below).

## What makes it work here

1. **A PCIe switch between the GPUs.** Every GPU sits in an x16 slot of a PCIe switch board
   built on a Broadcom PEX88096 (96 lanes, PCIe Gen4; `lspci` names it
   `PEX880xx PCIe Gen 4 Switch [1000:c010]`). The switch board connects to one CPU root port
   (Ryzen 9 5900X, AM4) over one Gen4 x16 link. GPU-to-GPU traffic turns around inside the
   switch and does not cross the CPU root complex. `nvidia-smi topo -m` shows `PXB` between
   every pair. The NVMe drives sit behind a second PEX880xx switch on another CPU root port.
2. **NVIDIA's open kernel modules with the GeForce P2P patch.** NVIDIA's stock driver refuses
   peer access between GeForce cards (`canAccessPeer` 0, vLLM falls back to NCCL through host
   memory). We build NVIDIA's open kernel modules 610.43.02 from
   [aikitoria/open-gpu-kernel-modules](https://github.com/aikitoria/open-gpu-kernel-modules),
   branch `610.43.02-p2p` (commit message "Combined P2P mod based on the one by geohot, 5090
   support by nimlgen, NVLink support by valdemardi"; geohot's original P2P patch is in
   [tinygrad/open-gpu-kernel-modules](https://github.com/tinygrad/open-gpu-kernel-modules)).
   We run that branch's head `14de73d8`; the repo has `-p2p` branches for other driver
   versions too (for example `610.57.04-p2p`, listed 2026-12-05). The kernel module version
   must equal the installed user-space driver version.
3. **A large BAR1 on every card.** All cards report BAR1 32768 MiB (Resizable BAR on in the
   BIOS and a VBIOS that declares it). A card with a 256 MiB BAR1 passed a P2P copy test and
   then hung NCCL (trap 2 below).

Not measured here: P2P through a CPU root complex without a switch on cards with a large BAR1
(our only root-complex attempt used 256 MiB BAR1 cards, see the last section), other GeForce
generations,
other drivers, NVLink.

## Transport (2026-09-16, four RTX 3090, driver 610.43.02 open + P2P patch)

NVIDIA `p2pBandwidthLatencyTest` (cuda-samples 12.8), every pair of the four cards:

| | P2P off | P2P on |
|---|---|---|
| Unidirectional bandwidth | 10.0–11.1 GB/s | 26.31–26.32 GB/s |
| Bidirectional bandwidth | 11.2–12.1 GB/s | 52.08–52.10 GB/s |
| GPU-to-GPU latency | 16.3–18.3 µs | 1.35–1.38 µs |

Our own `cudaMemcpyPeer` check (256 MiB per pair, data compared after the copy): 25.54–25.58 GB/s
on all 12 ordered pairs, 0 bad elements on 12/12.

## What it is worth in serving

Tensor parallel 2 on two RTX 3090 behind the switch, except the TP4 row.

| Date, model, engine | Arms | Result |
|---|---|---|
| 2026-09-11, Qwen3.8-27B, vLLM 0.28.0, AWQ-INT4 + DFlash2 K=7 ([notes §11](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes/blob/main/FIELD_NOTES.md)) | P2P with custom all-reduce vs stock module (host staging, PYNCCL only) | decode tok/s +22.0% and aggregate tok/s +20.8% (means over 12 configs); ITL p99 103.5 → 76.5 ms; n=1 code 211 → 265 tok/s, prose 64 → 74 |
| 2026-09-16, Qwen3.8-27B, vLLM 0.28.0, TP4 on four RTX 3090 ([notes README](https://github.com/uraniumchonk/vllm-hybrid-mamba-notes#pcie-p2p)) | P2P on vs `NCCL_P2P_DISABLE=1` + no custom all-reduce, one run per point | mean decode over 6 prompt types 164.4 vs 103.8 tok/s |
| 2026-11-04, Qwen3.8-27B, vLLM 0.33.0 (E022, [07-multi-gpu-communication](../skills/engine-internals/references/07-multi-gpu-communication.md)) | two P2P all-reduce backends, per call at 80 KB | custom all-reduce 8.19 µs; FlashInfer PCIe IPC 3.30 µs; per decode step 1.34 vs 1.05 ms at 1 request, 3.32 vs 2.62 ms at 4 |
| 2026-12-04, Qwen4-35B-A3B, PR #71659 tree without our patches, MTP 1, one run per level | FlashInfer PCIe IPC all-reduce vs `NCCL_P2P_DISABLE=1` + `--disable-custom-all-reduce` | aggregate tok/s at 1 request +10% (sweep, 210.99 vs 192.11) and +15% (single bench, 199.96 vs 173.83); 4 requests +12.5% (564.37 vs 501.54); 6 / 12 / 16 / 24 requests +20.6 / +29.2 / +17.6 / +30.7%; 8 requests +54.6% (the P2P-off arm read lower at 8 than at 6 requests: 586.77 vs 627.62) |

Our production environment for the 35B: `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`,
`NCCL_P2P_DISABLE=0`, `NCCL_P2P_LEVEL=PXB`, `NCCL_CUMEM_ENABLE=0`
([model README](../qwen4-35b-a3b/README.md#production-environment-switches)).

vLLM turns custom all-reduce off on more than two PCIe-only GPUs, so the TP4 row's P2P arm
ran its all-reduce on NCCL over P2P.

## Check your machine

```bash
nvidia-smi topo -m          # PXB or PIX between the GPUs = a PCIe switch between them
nvidia-smi topo -p2p r      # OK between the GPUs = the driver grants peer reads
grep "Open Kernel Module" /proc/driver/nvidia/version     # present = open module loaded
nvidia-smi -q | grep "GSP Firmware Version"               # a version number, not N/A
nvidia-smi -q | grep -A1 "BAR1 Memory Usage"              # Total: tens of GiB, not 256 MiB
sudo lspci -vvv -s <gpu> | grep -A2 "Resizable BAR"       # supported sizes past 256MB
```

- `p2pBandwidthLatencyTest` from cuda-samples: P2P on should read far above P2P off (ours: 26.3
  vs 10–11 GB/s). A bandwidth number alone is not proof: run `simpleP2P` (it compares the data)
  and start one NCCL all-reduce. Our 256 MiB BAR1 cards printed bandwidth while copying zeros
  (last section).
- vLLM start log: with P2P the all-reduce backends include `CUSTOM` (and
  `FLASHINFER_PCIE_IPC` when its switch is set); `Using ['PYNCCL']` alone means no P2P.
- A path through the CPU root complex (`NODE`, `PHB`, `SYS` in `topo -m`) behaves differently
  from ours; measure it before you reuse our numbers.

## Build and install the module (as we did; Linux, run as root where marked)

```bash
# needs linux-headers for the running kernel and the user-space driver of the same version
git clone -b 610.43.02-p2p https://github.com/aikitoria/open-gpu-kernel-modules
cd open-gpu-kernel-modules
make clean && make modules -j"$(nproc)"
sudo make modules_install            # -> /lib/modules/$(uname -r)/kernel/drivers/video/
# depmod prefers updates/dkms/; move the stock dkms build out of it and keep it for rollback
mkdir -p ~/nvidia-dkms-backup-"$(uname -r)"
sudo mv /lib/modules/"$(uname -r)"/updates/dkms/nvidia*.ko* ~/nvidia-dkms-backup-"$(uname -r)"/
sudo depmod -a "$(uname -r)"
sudo reboot
```

Rollback: copy the backed-up `.ko*` files back into `updates/dkms/`, `depmod -a`, reboot.

## Traps we hit

1. **A kernel upgrade drops P2P without an error (2026-09-10).** dkms rebuilds the stock module
   into `updates/dkms/`, which depmod loads before the open module in `kernel/drivers/video/`.
   The stock module honors `NVreg_EnableGpuFirmware=0`, GSP goes off, peer access is refused,
   and vLLM runs on PYNCCL. After every kernel upgrade, rebuild the open module and run the
   checks above.
2. **"P2P test passes" and "NCCL works" are two checks (2026-09-17).** An ASUS TUF RTX 3090 in
   its Q-mode BIOS (VBIOS 94.02.26.40.6B) got a 256 MiB BAR1. `cudaMemcpyPeer` passed
   (`canAccessPeer` 1, 25.7 GB/s), the driver asserted while computing the P2P mailbox address
   (`kern_bus_gm200.c:89`, `kern_bus.c:298`), and the first NCCL warm-up all-reduce hung with
   every vLLM worker waiting in a stream synchronize. Its P-mode BIOS (94.02.42.00.B4) declares
   a 32 GiB BAR1 and works (our incident notes of that day; all four cards read BAR1 32 GiB again
   on 2026-09-21). Check BAR1 on every card, and start one NCCL all-reduce, before
   you trust a copy test.
3. **`lspci` reports `Unknown header type 7f` on healthy PEX88096 ports.** Read a port's
   command register instead: `setpci -s <port> 0x04.w` prints `ffff` when the switch has left
   the bus.
4. **The switch board's power inputs carry the whole GPU tree (2026-09-17).** The board takes
   its own power (two EPS 8-pin and one 24-pin-style input) and feeds slot power to every GPU
   under it (about 60 W per slot, read at the UPS on 2026-11-21). On 2026-09-17 the 850 W
   supply that fed the board and two of the four cards' 8-pin inputs went to 0 V. The whole
   GPU-side switch tree read `ffff`, and all four GPUs dropped off the bus at once (Xid 79),
   the two cards powered by the other supply included, because their upstream switch was
   gone. The NVMe switch on another root port stayed up. The board's LEDs stayed lit: they
   draw from the motherboard. The board now runs from the 1300 W supply.
5. **The open module always runs GSP.** It ignores `NVreg_EnableGpuFirmware=0`; on our machine the
   stock module with that option ran without GSP and without P2P (trap 1). GSP errors (Xid 120, for example) need GSP
   to be running, so when you compare two crashes, check which module was loaded in each.

## Cards that did not get P2P here: memory-modded RTX 3080 20GB (2026-07)

Before the RTX 3090s, the same machine ran three RTX 3080 20GB cards sold as memory-modded
(PCI `10DE:2206`, subsystem `10DE:146D`, VBIOS `94.02.27.00.14`, board project G132-0020) with
the same patched open module 610.43.02. They never ran P2P correctly.

- **BAR1 stayed at 256 MiB.** The cards' Resizable BAR capability listed 64, 128 and 256 MB
  only. One card alone in a CPU x16 slot read the same, so the limit sat in the card, not in
  the board or the slot split. NVIDIA's Resizable BAR firmware updater for Linux answered
  "Unsupported by this tool, contact card vendor".
- **No 20 GB VBIOS with Resizable BAR was found (2026-07-23).** All 8 public RTX 3080 20GB
  entries on TechPowerUp's VGA BIOS database had the Resizable BAR flag off, including a
  Colorful `94.02.27.00.2B` that a forum post said had it on. The ROM is signed, so turning the
  flag on by hand means re-signing it, which we could not do (2026-07-20).
- **On a CPU slot split (x4/x4/x4, `PHB`), 2026-07-15:** `canAccessPeer` was 1 on every pair
  and `nvidia-smi topo -p2p r` read OK; `simpleP2P` failed its data check with all zeros,
  `cudaMemcpyPeer` returned wrong data, and the bandwidth test still printed about
  6.3–6.7 GB/s. The kernel log showed the two driver asserts of trap 2 (`kern_bus.c:298`,
  `kern_bus_gm200.c:89`). Copies staged through host memory were correct.
- **Behind the PCIe switch (`PXB`), 2026-07-23:** `p2pBandwidthLatencyTest` read 16.9 GB/s with
  P2P on against 11.1 GB/s off (latency about 1.2 vs 17 µs). vLLM TP2 with NCCL P2P and custom
  all-reduce on stopped after NCCL init in two starts (the first showed no progress for 4 minutes). With
  `NCCL_P2P_DISABLE=1` and `--disable-custom-all-reduce` it started in 85 s, so those cards
  served without P2P.

Both cases on this machine where the patched module granted peer access and then failed had a
256 MiB BAR1: these 3080 20GB cards, and the ASUS RTX 3090 in its Q-mode BIOS (trap 2). Both
logged the same two asserts (on the 3080s read on 2026-07-15; the kernel log of 2026-07-23 was not
read). Our reading, not isolated by a single-variable test: the patched module
needs a large BAR1 for its peer mapping. With a 32 GiB BAR1 on the same switch and driver the
RTX 3090s pass the data check (transport section). Other modded cards (RTX 4090 48 GB, RTX 2080
Ti 22 GB, and so on) are not measured here; read their BAR1 and its supported sizes first.

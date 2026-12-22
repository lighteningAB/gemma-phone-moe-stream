# 12 GB phones: the neural chip is opt-in

User decision 2026-12-21, after slice D's memory test (results/npu-s1d-20261221, section 4: with 4 GiB held, the check's CPU step left free memory 87 MB above the app's floor and Android closed 27 cached apps).

| Phone (MemTotal) | Auto picks |
|---|---|
| under 10.5 GiB (8 GB class) | CPU |
| 10.5 to 13.5 GiB (12 GB class) | CPU. The screen says: "12 GB phone: the neural chip is opt-in here (memory is tight); set Neural chip to NPU to use it". The NPU setting still works after a passed check, and the memory guard still applies. |
| 13.5 GiB or more (16 GB class) + V73 or newer | NPU after a passed check |

Where the 12/16 GB cut falls: a 12 GB phone has at most 12 GiB of RAM, so its MemTotal is always below 12 GiB and never reaches the 13.5 GiB cut. A 16 GB phone reports less than 16 GiB after firmware carve-outs: Phone 3 reports 15,554,856 kB (14.83 GiB). Unit tests cover 12.0 GiB and cut - 1 kB (CPU), and 14.0 GiB, Phone 3 and the cut itself (NPU).

Tests: `test-before.txt` (new tests with the old pick: 4 of 36 fail), `test-after.txt` (36 of 36 pass).

Phone 3 check of f6ac0e7d (2026-12-22, phone hot at 46 C, ignore speed): Auto picked the NPU (16 GB, V73), the check passed in 14.5 s (16 of 16, max gap 0.00), and one reply came back normal. Screenshot `phone3-auto-npu-f6ac0e7d.png`, log `phone3-auto-npu-f6ac0e7d.log`.

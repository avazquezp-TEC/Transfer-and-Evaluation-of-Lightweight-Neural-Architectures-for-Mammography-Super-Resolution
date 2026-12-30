## Parameter-Matched Random BASS Control (`NAS4BASS`)

This control experiment generates five random BASS architectures matched to the parameter budgets of the NAS-discovered models (`A1`–`A5`) using a customized `random_search.py` built on top of [`SergioSarmientoRosales/NAS4BASS`](https://github.com/SergioSarmientoRosales/NAS4BASS). It keeps the existing command-line interface of `main.py` unchanged.

### Prerequisites and File Placement

1. Clone or download [`SergioSarmientoRosales/NAS4BASS`](https://github.com/SergioSarmientoRosales/NAS4BASS).
2. Replace the original `search/random_search.py` file in the cloned repository with the custom `random_search.py` provided here.

### How It Works

The `Random_Latin` class implements stratified random sampling over the 84-bit BASS encoding (`n_var=84`), inferring the token-to-bit mappings directly from the project's own decoder (`self.problem.get_decoded_ind`) to avoid duplicating Gray-code or bit-endianness assumptions.

- **Stratified Architecture Sampling:** For each candidate, the global input-channel scale is sampled from the 4 valid options, and the number of active operations is sampled uniformly from `0`–`9` across the 3 branches (each with 3 operation slots). Active operation, kernel, and repetition choices are sampled randomly; inactive slots are fixed to the canonical identity encoding (`operation=7, kernel=0, repetition=0`) to avoid duplicate phenotypes.
- **Parameter-Budget Matching:** Each of the 5 individuals is sampled until a unique genotype falls within `±10%` of its target `A1`–`A5` parameter count (up to `100,000` attempts per band):

| Model Slot | Target Parameters ($\times 2$) | Allowed Band ($\pm 10\%$) |
| :---: | :---: | :---: |
| **1 (`A1`)** | 2,200 | 1,980 – 2,420 |
| **2 (`A2`)** | 4,300 | 3,870 – 4,730 |
| **3 (`A3`)** | 16,600 | 14,940 – 18,260 |
| **4 (`A4`)** | 29,400 | 26,460 – 32,340 |
| **5 (`A5`)** | 112,030 | 100,827 – 123,233 |

### Usage Example

Run from the root of the `NAS4BASS` repository to generate the 5 reported random control architectures:

```bash
python main.py --search random --pop-size 5 --n-gen 1 --seed 1

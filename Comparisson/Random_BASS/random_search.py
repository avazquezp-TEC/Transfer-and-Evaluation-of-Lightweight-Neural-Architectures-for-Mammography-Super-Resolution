from __future__ import annotations

import csv
import os
from itertools import product

import numpy as np
from tqdm import tqdm

from search.base import BaseSearch


class Random_Latin(BaseSearch):
    """Random BASS controls matched to the A1--A5 parameter budgets.

    This class is intentionally specialized for the reviewer-response control
    experiment. It does not modify the command-line interface in main.py.
    Run it with: --search random --pop-size 5 --n-gen 1.
    """

    # A1--A5 parameter budgets at x2. Each band is target +/- 10%.
    _TARGET_PARAMETER_COUNTS = (2_200, 4_300, 16_600, 29_400, 112_030)
    _RELATIVE_TOLERANCE = 0.10
    _MAX_ATTEMPTS_PER_BAND = 100_000
    _OPERATION_TOKEN_INDICES = tuple(1 + 3 * i for i in range(9))

    def _token_encoding_maps(self):
        """Infer token-to-bit mappings from the project's own decoder.

        This prevents the control sampler from duplicating assumptions about
        Gray-code ordering or bit endianness.
        """
        if self.problem.n_var != 84:
            raise ValueError(
                "The stratified random control is defined for the 84-bit BASS "
                f"encoding, but received n_var={self.problem.n_var}."
            )

        n_tokens = self.problem.n_var // 3
        probe = [0] * self.problem.n_var
        encoding_maps = []

        for token_index in range(n_tokens):
            value_to_bits = {}
            start = 3 * token_index

            for bits in product((0, 1), repeat=3):
                candidate = probe.copy()
                candidate[start : start + 3] = bits
                decoded = self.problem.get_decoded_ind(candidate)
                value_to_bits.setdefault(int(decoded[token_index]), list(bits))

            missing_values = set(range(8)).difference(value_to_bits)
            if missing_values:
                raise RuntimeError(
                    "Unable to infer decoded token values "
                    f"{sorted(missing_values)} at position {token_index}."
                )

            encoding_maps.append(value_to_bits)

        return encoding_maps

    @classmethod
    def _parameter_band(cls, target: int):
        lower = int(np.ceil(target * (1.0 - cls._RELATIVE_TOLERANCE)))
        upper = int(np.floor(target * (1.0 + cls._RELATIVE_TOLERANCE)))
        return lower, upper

    def _random_bass_genotype(self, encoding_maps):
        """Create a random BASS genotype with a random number of active blocks.

        Uniform binary sampling almost never produces ultra-compact BASS
        phenotypes. For the matched-control experiment, the number of active
        operations is sampled uniformly from 0--9, while all active operation,
        kernel, and repetition choices remain random. Rejected samples are
        filtered by the fixed parameter bands below.
        """
        n_tokens = self.problem.n_var // 3
        decoded = [0] * n_tokens

        # Global input-channel scale: four valid BASS options.
        decoded[0] = int(np.random.randint(0, 4))

        active_count = int(
            np.random.randint(0, len(self._OPERATION_TOKEN_INDICES) + 1)
        )
        active_positions = set(
            np.random.choice(
                self._OPERATION_TOKEN_INDICES,
                size=active_count,
                replace=False,
            ).tolist()
        )

        for branch_start in (1, 10, 19):
            for offset in (0, 3, 6):
                operation_index = branch_start + offset
                kernel_index = operation_index + 1
                repetition_index = operation_index + 2

                if operation_index in active_positions:
                    # Values 0--6 are non-identity BASS operations.
                    decoded[operation_index] = int(np.random.randint(0, 7))
                    decoded[kernel_index] = int(np.random.randint(0, 4))
                    decoded[repetition_index] = int(np.random.randint(0, 4))
                else:
                    # Canonical identity representation avoids duplicate
                    # phenotypes that differ only in inactive token values.
                    decoded[operation_index] = 7
                    decoded[kernel_index] = 0
                    decoded[repetition_index] = 0

        genotype = []
        for token_index, decoded_value in enumerate(decoded):
            genotype.extend(encoding_maps[token_index][decoded_value])

        return genotype

    def _sample_parameter_matched_individual(
        self,
        target,
        encoding_maps,
        used_genotypes,
        evaluation_id,
    ):
        lower, upper = self._parameter_band(target)

        for attempt in range(1, self._MAX_ATTEMPTS_PER_BAND + 1):
            ind = self._random_bass_genotype(encoding_maps)
            genotype_key = tuple(ind)
            if genotype_key in used_genotypes:
                continue

            obj = self.problem._evaluate_multi(ind, evaluation_id)
            params = int(obj[1])

            if lower <= params <= upper:
                used_genotypes.add(genotype_key)
                return ind, obj, {
                    "target_params": target,
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "sampling_attempts": attempt,
                }

        raise RuntimeError(
            "No random BASS architecture was found in the requested parameter "
            f"band [{lower}, {upper}] around {target} parameters after "
            f"{self._MAX_ATTEMPTS_PER_BAND:,} attempts."
        )

    def _save_population(self, pop, generation: int):
        if not self.output_file:
            return

        file_exists = os.path.exists(self.output_file)

        with open(self.output_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)

            if not file_exists:
                writer.writerow([
                    "generation",
                    "individual_id",
                    "decoded_architecture",
                    "predicted_psnr",
                    "params",
                    "target_params",
                    "band_lower",
                    "band_upper",
                    "sampling_attempts",
                ])

            for idx, (x, obj) in enumerate(zip(pop["X"], pop["F"])):
                decoded_arch = self.problem.get_decoded_ind(x)
                metadata = self._sampling_metadata[idx]

                writer.writerow([
                    generation,
                    idx,
                    " ".join(map(str, decoded_arch)),
                    float(obj[0]),
                    int(obj[1]),
                    metadata["target_params"],
                    metadata["lower_bound"],
                    metadata["upper_bound"],
                    metadata["sampling_attempts"],
                ])

    @staticmethod
    def _non_dominated_samples(front):
        def dominates(p, q):
            return all(p_i <= q_i for p_i, q_i in zip(p, q)) and any(
                p_i < q_i for p_i, q_i in zip(p, q)
            )

        indexes = []
        for i in range(len(front["F"])):
            p = front["F"][i]
            dominated = False
            for j in range(len(front["F"])):
                if i == j:
                    continue
                q = front["F"][j]
                if dominates(q, p):
                    dominated = True
                    break
            if not dominated:
                indexes.append(i)
        return indexes

    def run(self):
        if self.pop_size != len(self._TARGET_PARAMETER_COUNTS):
            raise ValueError(
                "This parameter-matched random control requires exactly "
                f"{len(self._TARGET_PARAMETER_COUNTS)} individuals, one for each "
                "predefined A1--A5 band. Run with --pop-size 5."
            )

        pop = {"X": [], "F": []}
        self._sampling_metadata = []
        used_genotypes = set()
        encoding_maps = self._token_encoding_maps()

        pbar = (
            tqdm(total=self.pop_size, desc="Stratified Random BASS", unit="ind")
            if self.verbose
            else None
        )

        for i, target in enumerate(self._TARGET_PARAMETER_COUNTS):
            ind, obj, metadata = self._sample_parameter_matched_individual(
                target=target,
                encoding_maps=encoding_maps,
                used_genotypes=used_genotypes,
                evaluation_id=i + 1,
            )

            pop["X"].append(ind)
            pop["F"].append(obj)
            self._sampling_metadata.append(metadata)

            if pbar is not None:
                pbar.update(1)

        if pbar is not None:
            pbar.close()

        self.problem.notify_generation(0)
        self._save_population(pop, generation=0)

        nds_index = self._non_dominated_samples(pop)
        nds = {
            "X": [pop["X"][i] for i in nds_index],
            "F": [pop["F"][i] for i in nds_index],
        }

        return pop, nds

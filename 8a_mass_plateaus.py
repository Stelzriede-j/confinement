# Try extracting plateau bands from the normalized lock zone energies by binning into quantized steps

import numpy as np
import matplotlib.pyplot as plt

# Values from the most recent normalized zone energy overlay (from lock_zone_yangmills.py)
zone_energies = np.array([
    0.0003236072299446162, 0.000271741021964525, 0.00028648168867824834,
    0.00024619013888127386, 0.0003018826499889287, 0.0003002874132119852,
    0.0003123070278745429, 0.0003539872556551619, 0.0003277123634481402,
    0.0002453533801493325, 0.0003423930223079263, 0.0002795896815206013,
    0.0002802055892538309
])

# Sort and normalize
zone_energies_sorted = np.sort(zone_energies)
normed = (zone_energies_sorted - np.min(zone_energies_sorted)) / (np.max(zone_energies_sorted) - np.min(zone_energies_sorted))

# Quantize into energy bins (simulate plateaus)
bin_size = 0.05
plateau_bins = np.round(normed / bin_size) * bin_size
unique_levels, counts = np.unique(plateau_bins, return_counts=True)

# Plot results
plt.figure(figsize=(10, 4), dpi=150)
plt.plot(normed, 'o-', label='Normalized Lock Zone Energies')
plt.title("Plateau Quantization of Lock Zone Energies", fontsize=14)
plt.xlabel("Zone Index (Sorted)")
plt.ylabel("Normalized Energy")
for level in unique_levels:
    plt.axhline(level, linestyle='--', color='gray', linewidth=0.75)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# Return plateau levels and how many zones fell into each
list(zip(unique_levels, counts))

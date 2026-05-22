import matplotlib.pyplot as plt

# Baca file .xvg dan ambil data
frames = []
percent_helix = []

with open("scount_from_csv.xvg", "r") as f:
    for line in f:
        if line.startswith("@") or line.startswith("#") or line.strip() == "":
            continue
        parts = line.strip().split()
        frame = int(parts[0])
        h = int(parts[1])
        e = int(parts[2])
        c = int(parts[3])
        total = h + e + c
        if total > 0:
            percent = (h / total) * 100
            frames.append(frame)
            percent_helix.append(percent)

# Plot hasilnya
plt.figure(figsize=(10, 5))
plt.plot(frames, percent_helix, label="Alpha Helix (%)", color='blue')
plt.xlabel("Frame")
plt.ylabel("Percentage of Alpha Helix")
plt.title("Alpha Helix Content Over Time")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("alpha_helix_percentage.png", dpi=300)
plt.show()

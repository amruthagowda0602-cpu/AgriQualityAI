
import os
from collections import Counter

label_folder = "onion_only_dataset/test/labels"

class_counts = Counter()

for filename in os.listdir(label_folder):
    if filename.endswith(".txt"):
        path = os.path.join(label_folder, filename)

        with open(path, "r") as file:
            for line in file:
                values = line.strip().split()

                if values:
                    class_id = int(values[0])
                    class_counts[class_id] += 1

print("TEST DATASET CLASS COUNTS:")

for class_id, count in sorted(class_counts.items()):
    print(f"Class {class_id}: {count} objects")

print("\nTotal labelled onions:", sum(class_counts.values()))

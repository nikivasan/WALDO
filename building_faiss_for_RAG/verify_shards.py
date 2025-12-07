import json
from glob import glob

all_ids = set()
dupes = set()

for path in sorted(glob("/storage/home/hcoda1/8/wstevens35/scratch/emp16/emp16_metadata_shard_*.jsonl")):
    with open(path, "r") as f:
        for line in f:
            obj = json.loads(line)
            img_id = obj["id"]
            if img_id in all_ids:
                dupes.add(img_id)
            all_ids.add(img_id)

print(f"✅ Total unique IDs: {len(all_ids)}")
print(f"❌ Duplicate IDs: {len(dupes)}")

if dupes:
    print("⚠️ Duplicate image IDs found!")
else:
    print("🎉 All shards are clean and unique!")
from collections import defaultdict

qrels = defaultdict(list)

with open("data/trec2019/2019qrels-docs.txt") as f:
    for line in f:
        qid, _, docid, rel = line.strip().split()

        qrels[qid].append(int(rel))

print()

print("Queries with judgments:", len(qrels))

print()

positive = []

for qid, rels in qrels.items():
    positive.append(sum(r > 0 for r in rels))

print("Minimum positive docs :", min(positive))
print("Maximum positive docs :", max(positive))
print("Average positive docs :", round(sum(positive)/len(positive),2))

print()

print("Example")

qid = list(qrels.keys())[0]

print(qid)
print(qrels[qid][:20])



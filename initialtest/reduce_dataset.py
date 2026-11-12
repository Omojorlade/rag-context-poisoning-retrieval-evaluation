input_file = "data/fulldocs.tsv"
output_file = "data/reduced_1000docs.tsv"

max_lines = 1000   # change this (e.g. 10000, 20000, 50000)

with open(input_file, "r", encoding="utf-8", errors="ignore") as infile, \
     open(output_file, "w", encoding="utf-8") as outfile:

    for i, line in enumerate(infile):
        if i >= max_lines:
            break
        outfile.write(line)

        if i % 10000 == 0:
            print(f"{i} lines processed...")

print("Done! Reduced dataset created.")
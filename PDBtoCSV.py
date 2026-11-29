import os
import csv
from Bio.PDB import PDBParser, PPBuilder

FOLDER = "Protein-FN"
DATA = os.path.join(FOLDER, "data")
DETAILS_CSV = os.path.join(FOLDER, "protein_details.csv")
OUTPUT_CSV = "Dataset.csv"


# Load protein_details.csv as dict { file_name: function }
function_dict = {}
with open(DETAILS_CSV, newline="") as in_file:
    reader = csv.DictReader(in_file)          # columns: protein, chain, group
    for row in reader:
        function_dict[row["protein"].strip()] = row["group"].strip()

# Prepare the output CSV
with open(OUTPUT_CSV, "w", newline="") as out_file:
    writer = csv.writer(out_file)
    writer.writerow(["file_name", "name", "sequence", "function"])

    # Loop over every .pdb file in the folder
    for fname in sorted(os.listdir(DATA)):
        if not fname.lower().endswith(".pdb"):
            continue

        filepath = os.path.join(DATA, fname)
        base_name = os.path.splitext(fname)[0]   # e.g. "1ABC"

        # Read the PDB with BioPython
        parser = PDBParser(QUIET=True)
        structure = parser.get_structure(base_name, filepath)

        # "name" = structure/entity name read from the file.
        try:
            # PDB files store the molecule name in the header
            name = structure.header.get("name").strip()
            if not name or name in ("UNDEFINED", "unknown"):
                name = base_name
        except (IndexError, AttributeError):
            name = base_name

        # "sequence" = the concatenated amino-acid sequence
        ppb = PPBuilder()
        seq_parts = []

        for pp in ppb.build_peptides(structure):
            seq = pp.get_sequence()
            seq_parts.append(str(seq))  # Convert to standard Python string

        sequence = "".join(seq_parts)

        # Skip if sequence is missing
        if not sequence:
            print(f"File {fname} has missing sequence.")
            continue

        # Look up the function from protein_details.csv
        function = (
                function_dict.get(base_name)
                or function_dict.get(fname)
        )

        # Skip if function is missing
        if not function:
            print(f"File {fname} has missing function label.")
            continue

        # Write the row
        writer.writerow([fname, name, sequence, function])

        print(f"Processed: {fname}  |  name={name}  |  "
              f"seq_len={len(sequence)}  |  function={function}")

print(f"\nDone. {OUTPUT_CSV} written successfully.")

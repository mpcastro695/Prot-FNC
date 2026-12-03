# Prot-FNC

[![Badge](<https://img.shields.io/badge/experimental-grey>)](#)

Scripts for training a model to predict protein function. For a given a protein sequence, predict probabilities for each of six functional categories: 
* Carbonic Anhydrase
* Isomerase
* Kinase
* Phosphatase
* Protease
* Receptor


## Environment Setup
You will need an environment with Python 3.10+ (used v. 3.13.18) and the following packages installed:

| Package | V. Used |
| ------- | ------: |
| BioPython | 1.88 |
| Torch | 2.10.0 |
| Pandas | 3.0.1 |
| TorchMetrics | 1.8.2 |
| Core ML Tools* | 9.0 |
| ExecuTorch* | 1.1.0 |

*Only required for `Conversion.py`.
 
## Dataset Preparation
This model uses the [Protein-FN](https://huggingface.co/datasets/Protein-FN/Protein-FN) dataset introduced in the paper *Do Protein Transformers Have Biological Intelligence?* by Lin et al. It has over 9000 examples sourced from the Protein Data Bank (PDB), each labeled with one of six functional categories. The dataset consists of a set of PDB files and a CSV file containing the labels. 

Running `PDBtoCSV.py` compiles them into a single CSV with both the protein sequences and labels (`Dataset.csv`).

## Training
With the dataset prepared, run the script `Training.py`. It will:

1.	Load the model architecture from `Model.py`

2.	Load the dataset from `Dataset.csv` (see *Dataset Preparation*) and split it into train and test sets.

3.  Train the model for a number of epochs (default of 20), validating after each.

4.	Save the trained weights as `Prot-FNC.pt`, along with a validation report.


## Conversion
Optionally, run `Conversion.py` to convert the trained PyTorch model to both a [Core ML](https://developer.apple.com/documentation/coreml/getting-a-core-ml-model) model package and an [ExecuTorch](https://docs.pytorch.org/executorch/1.1/runtime-overview.html) program file. The full model, stored in Float16 precision, is under 60 KB.

## Performance

Training for 20 epochs (with a batch size of 32) gives the following results on the validation set:

| Class | Accuracy | Precision | Recall | F1 |
|-------|----------|-----------|--------|----|
| Carbonic Anhydrase | 1.00 | 1.00 | 0.98 | 0.99 |
| Isomerase | 0.98 | 0.73 | 0.91 | 0.81 |
| Kinase | 0.99 | 0.97 | 1.00 | 0.99 |
| Phosphatase | 1.00 | 0.95 | 1.00 | 0.98 |
| Protease | 0.99 | 1.00 | 0.98 | 0.99 |
| Receptor | 0.99 | 0.95 | 0.97 | 0.96 |


## Core ML

Add the model package, tokenizer and vocab files (`Prot_FNC.mlpackage`, [`ProtTokenizer.swift`](<Prot-FNC Demo/Prot-FNC Demo/ProtTokenizer.swift>), `vocab.txt`) to your project. Xcode will automatically generate a class for your model package. The tokenizer has a vocab of 21 AA IDs and uses `0` as the padding ID. The tokenizer expects as input up to 512 upper-cased, single-letter AAs. 

To run inference on a sequence:

```
let model = try! Prot_FNC()
let tokenizer = ProtTokenizer()

let exampleInput = “AQSVPYGVSQIKAPALHSQGYCGSNVKVAVIDSGIDSSHPDLKVAGGASMVPSETNPFQDNNSHGTHVAGTVAALNNSIGVLGVAPCASLYAVKVLGADGSGQYSWIINGIEWAIANNMDVINMSLGGPSGSAALKAAVDKAVASGVVVVAAAGNEGTSGSSSTVGYPAKYPSVIAVGAVDSSNQRASFSSVGPELDVMAPGVSIQSTLPGNKYGAYSGTMASPHVAGAAALILSKHPNWTNTQVRSSLENTTTKLGDSFYYGKGLINVQAAAQ”

let inputIDs = tokenizer.tokenize(protSequence: exampleInput)

guard let prediction = try? model.prediction(input_ids: inputIDs) else {
                            fatalError("Unexpected runtime error.")
                    }
output = prediction.probabilities
```

![Screenshot](<Prot-FNC Demo/Prot-FNC Demo/Assets.xcassets/Screenshot.imageset/Screenshot.png>)

## ExecuTorch (RP Pico 2)
Follow the steps [here](https://github.com/mpcastro695/Prot-LOC#executorch-rp-pico-2) to compile the .pte model file and ExecuTorch runtime into a .uf2 file (`executorch_pico.uf2`) that can be flashed onto a RP Pico 2.
//
//  ContentView.swift
//  Prot-FNC Demo
//
//  Created by Martin Castro on 11/16/26.
//

import SwiftUI
import CoreML

struct ContentView: View {
    
    let model = try! Prot_FNC()
    let tokenizer = ProtTokenizer()
    let labels = ["Carbonic Anhydrase",
                  "Isomerase",
                  "Kinase",
                  "Phosphatase",
                  "Protease",
                  "Receptor"]
    
    @State private var entry = String()
    @State private var output: MLMultiArray? = nil
    @State private var missingInput = false
    
    var body: some View {
        HStack {
            VStack(alignment: .center) {
                Image(systemName: "puzzlepiece")
                    .resizable()
                    .fontWeight(.bold)
                    .foregroundStyle(.secondary)
                    .opacity(0.6)
                    .frame(width: 90, height: 60)
                    .padding(.bottom)
                TextField("Protein Sequence", text: $entry, axis: .vertical)
                    .textFieldStyle(RoundedBorderTextFieldStyle())
                    .frame(height: 80)
                Text("Enter up to 512 amino acids.")
                    .font(.caption)
                    .padding(.bottom)
                Button("Predict") {
                    let cleanedEntry = entry.components(separatedBy: .whitespacesAndNewlines).joined()
                    guard !cleanedEntry.isEmpty else {
                        missingInput = true
                        return
                    }
                    let inputIDs = tokenizer.tokenize(protSequence: cleanedEntry)
                    guard let prediction = try? model.prediction(input_ids: inputIDs) else {
                            fatalError("Unexpected runtime error.")
                    }
                    output = prediction.probabilities
                }
                .buttonStyle(.borderedProminent)
                Button("Reset") {
                    entry = ""
                    output = nil
                }
            }
            .frame(minWidth: 420)
            
            Divider()
                .padding(.horizontal, 5)
            
            VStack(alignment: .center) {
                if output != nil {
                    let probabilities = convertToArray(from: output!)
                    Text("Predictions")
                        .font(.headline)
                        .padding(.bottom)
                    HStack{
                        VStack(alignment: .leading){
                            ForEach (0..<labels.count, id: \.self) { index in
                                Text("\(labels[index]):")
                                    .padding(.bottom, 2)
                            }
                        }
                        .padding(.trailing)
                        VStack(alignment: .trailing){
                            ForEach (0..<probabilities.count, id: \.self) { index in
                                let percent = probabilities[index] * 100
                                let formattedPercent = String(format: "%.2f", percent)
                                Text("\(formattedPercent)%")
                                    .padding(.bottom, 2)
                            }
                        }
                    }
                }
                else {
                    Text("Enter a protein sequence and click 'Predict'.")
                        .frame(maxWidth: 200)
                }
                
            }
            .frame(minWidth: 220)
        }
        .frame(minHeight: 300)
        .padding()
        .alert("No Amino Acids Entered.", isPresented: $missingInput) {
            Button("OK", role: .cancel) { }
        }
    }
    
    private func convertToArray(from mlMultiArray: MLMultiArray) -> [Float32] {
        let length = mlMultiArray.count
        let floatPointer = mlMultiArray.dataPointer.bindMemory(to: Float32.self, capacity: length)
        let floatBuffer = UnsafeBufferPointer(start: floatPointer, count: length)
        let output = Array(floatBuffer)
        
        return output
    }
}



#Preview {
    ContentView()
}

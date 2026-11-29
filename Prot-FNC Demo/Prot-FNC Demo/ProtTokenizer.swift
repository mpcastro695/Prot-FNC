//
//  ProtTokenizer.swift
//
//
//  Created by Martin Castro on 4/4/23.
//

import Foundation
import CoreML

public class ProtTokenizer {
    
    static let maxTokens = 512
    static let paddingID = 0
    private var vocab: [Substring: Int] = [:]
    
    public var aaSequence: [String] = []
    public var idSequence: [Int] = []

    public init(){
        vocab = self.loadVocabulary()
    }

    private func loadVocabulary() -> [Substring: Int] {
        let fileName = "vocab"
        let expectedVocabularySize = 21

        guard let url = Bundle.main.url(forResource: fileName, withExtension: "txt") else {
            fatalError("Vocabulary file is missing")
        }
        guard let rawVocabulary = try? String(contentsOf: url, encoding: .utf8) else {
            fatalError("Vocabulary file has no contents.")
        }
        let words = rawVocabulary.split(separator: "\n")
        guard words.count == expectedVocabularySize else {
            fatalError("Vocabulary file is not the correct size.")
        }
        let values = 1...words.count
        let vocabulary = Dictionary(uniqueKeysWithValues: zip(words, values))
        return vocabulary
    }

    private func replaceUnkownAminoAcids(protSequence: String) -> String {
        // Bridge to NSString to access APIs for replacing substrings
        var cleanedString = protSequence.filter { !$0.isWhitespace } as NSString
        cleanedString = cleanedString.replacingOccurrences(of: "U", with: "X") as NSString
        cleanedString = cleanedString.replacingOccurrences(of: "Z", with: "X") as NSString
        cleanedString = cleanedString.replacingOccurrences(of: "O", with: "X") as NSString
        cleanedString = cleanedString.replacingOccurrences(of: "B", with: "X") as NSString
        return cleanedString as String
    }

    public func tokenize(protSequence: String) -> MLMultiArray {
        let upperCasedString = protSequence.uppercased()
        let cleanedAAString = replaceUnkownAminoAcids(protSequence: upperCasedString)
        let aaArray = Array(cleanedAAString).map{String($0)}
        
        // Truncate sequences longer than 1024
        aaSequence = Array(aaArray.prefix(ProtTokenizer.maxTokens))
        
        // Map AA IDs to integer IDs
        var idSequence: [Int] = Array(repeating: 0, count: ProtTokenizer.maxTokens)
        for (index, aa) in aaSequence.enumerated() {
            let id = vocab[Substring(aa)] ?? 21 // If not found, map to unknown (X)
            idSequence[index] = id
        }

        return MLMultiArray(MLShapedArray(scalars: idSequence.compactMap{Int32($0)}, shape: [1, ProtTokenizer.maxTokens]))
    }

}

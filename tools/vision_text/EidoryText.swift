import Foundation
import Vision
import ImageIO

// One JSON path per line. Keeping Vision in one process amortizes model startup.
while let line = readLine() {
    let reply: [String: String] = autoreleasepool {
        do {
            let path = try JSONDecoder().decode(String.self, from: Data(line.utf8))
            let url = URL(fileURLWithPath: path)
            guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else {
                return ["error": "无法读取图片"]
            }
            let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                           kCGImageSourceCreateThumbnailWithTransform: true,
                                           kCGImageSourceThumbnailMaxPixelSize: 4096]
            guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
                return ["error": "无法解码图片"]
            }
            let request = VNRecognizeTextRequest()
            request.recognitionLevel = .accurate
            request.recognitionLanguages = ["zh-Hans", "zh-Hant", "en-US"]
            request.usesLanguageCorrection = true
            try VNImageRequestHandler(cgImage: image).perform([request])
            let text = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
            return ["text": text.joined(separator: "\n")]
        } catch {
            return ["error": error.localizedDescription]
        }
    }
    if let data = try? JSONSerialization.data(withJSONObject: reply) {
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data([10]))
    }
}

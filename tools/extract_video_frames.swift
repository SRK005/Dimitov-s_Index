import Foundation
import AVFoundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

guard CommandLine.arguments.count >= 3 else {
    fputs("usage: extract_video_frames <video> <output_dir> [seconds... ]\n", stderr)
    exit(2)
}

let input = URL(fileURLWithPath: CommandLine.arguments[1])
let outputDir = URL(fileURLWithPath: CommandLine.arguments[2])
let times = CommandLine.arguments.dropFirst(3).compactMap { Double($0) }
try FileManager.default.createDirectory(at: outputDir, withIntermediateDirectories: true)

let asset = AVAsset(url: input)
let generator = AVAssetImageGenerator(asset: asset)
generator.appliesPreferredTrackTransform = true
generator.requestedTimeToleranceBefore = .zero
generator.requestedTimeToleranceAfter = .zero

for second in times {
    let time = CMTime(seconds: second, preferredTimescale: 600)
    do {
        let image = try generator.copyCGImage(at: time, actualTime: nil)
        let name = String(format: "t%06.1fs.jpg", second)
        let destination = outputDir.appendingPathComponent(name)
        guard let dest = CGImageDestinationCreateWithURL(destination as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { continue }
        CGImageDestinationAddImage(dest, image, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
        CGImageDestinationFinalize(dest)
        print(destination.path)
    } catch {
        fputs("Could not extract (second)s: \(error)\n", stderr)
    }
}

// Copyright (c) 2026, Helmut Kaufmann <software@mercator.li> - BSD-3-Clause, see LICENSE
import AppKit
import ImageIO
import SharpenerCore
import SwiftUI
import UniformTypeIdentifiers

@main
struct SharpenerApp: App {
    init() {
        NSApplication.shared.setActivationPolicy(.regular); NSApplication.shared.activate(ignoringOtherApps: true)
        if let out = ProcessInfo.processInfo.environment["SHARPENER_SELFTEST"] {   // headless check of the bundle
            var msg = "weights: \(Engine.weightsURL().path)\n"
            do { _ = try loadModel(weights: Engine.weightsURL(), precision: .float32); msg += "model loaded OK\n" }
            catch { msg += "FAILED: \(error)\n" }
            try? msg.write(toFile: out, atomically: true, encoding: .utf8); exit(0)
        }
    }
    var body: some Scene {
        WindowGroup("Sharpener") { ContentView().frame(minWidth: 1000, minHeight: 640) }
            .commands { AboutCommand() }
        Settings { SettingsView() }
        Window("About Sharpener", id: "about") { AboutView() }
            .windowResizability(.contentSize)
    }
}

enum Mode: String, CaseIterable, Identifiable { case classic = "Classic", ai = "AI"; var id: String { rawValue } }

/// Runs the actual work; keeps the loaded network between images.
final class Engine: @unchecked Sendable {
    private var model: RRDBNet?
    private var loadedPrecision: Precision?
    var cancelled = false

    /// Weights are bundled in the app; fall back to a copy next to the app or in Application Support.
    static func weightsURL() -> URL {
        let name = "RealESRGAN_x4plus.safetensors"
        let fm = FileManager.default
        var candidates: [URL] = []
        if let u = Bundle.main.url(forResource: "RealESRGAN_x4plus", withExtension: "safetensors") { candidates.append(u) }
        if let r = Bundle.main.resourceURL { candidates.append(r.appendingPathComponent(name)) }
        candidates.append(Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("models/" + name))
        candidates.append(URL(fileURLWithPath: NSHomeDirectory() + "/Library/Application Support/Sharpener/" + name))
        return candidates.first { fm.fileExists(atPath: $0.path) } ?? candidates[0]
    }

    func process(_ input: FloatImage, resize: ResizeSpec = .none, mode: Mode, sigma: Double, strength: Float, keepRGB: Bool,
                 precision: Precision, tile: Int, adv: Advanced = Advanced(), progress: @escaping (Double) -> Void) throws -> FloatImage {
        let img = try resized(input, resize)
        if mode == .classic {
            return sharpenClassic(img, sigma: sigma, psf: adv.psf, iterations: adv.iterations, tv: Float(adv.tv))
        }
        if model == nil || loadedPrecision != precision {
            model = try loadModel(weights: Engine.weightsURL(), precision: precision)
            loadedPrecision = precision
        }
        let grey = !keepRGB && isGrey(img)
        let src = grey ? makeGrey(img) : img
        var st = AISettings(); st.precision = precision; st.tile = tile; st.keepScale = adv.keepScale
        var r = enhanceAI(src, model: model!, settings: st, progress: progress)
        if grey { r = makeGrey(r) }
        if adv.keepScale { return r }          // 4x result: nothing to blend with
        return blend(original: src, result: r, strength: strength)
    }
}

/// Fine-tuning options (the command-line --psf, --iterations, --tv, --keep-scale).
struct Advanced: Sendable {
    var psf: PSFKind = .gauss
    var iterations = 30
    var tv = 0.002
    var keepScale = false
}

/// A 4x result is no longer the original size, so the resolution (DPI) is dropped.
func outInfo(_ info: ImageInfo, _ mode: Mode, _ adv: Advanced) -> ImageInfo {
    var i = info
    if mode == .ai && adv.keepScale { i.dpiX = nil; i.dpiY = nil }
    return i
}

struct Item: Identifiable {
    enum State { case pending, working, done(String), failed(String) }
    let id = UUID()
    let url: URL
    var state: State = .pending
    var thumb: NSImage?
}

@MainActor final class Model: ObservableObject {
    @Published var items: [Item] = []
    @Published var current: UUID? { didSet { if current != oldValue { loadSelected() } } }   // shown in the preview
    @Published var ticked: Set<UUID> = []                                                  // for batch / remove
    @Published var askFolder = false
    @Published var original: FloatImage?
    @Published var info = ImageInfo()
    @Published var result: FloatImage?
    @Published var preview: NSImage?
    @Published var originalPreview: NSImage?
    @Published var mode: Mode = .ai
    @Published var sigma = 1.5
    @Published var advanced = Advanced()
    @Published var strength = 1.0
    @Published var keepRGB = false
    @Published var busy = false
    @Published var progress = 0.0
    @Published var status = "Add images (TIFF, PNG or JPEG), or drop them here."
    @AppStorage("precision") var precision = Precision.float32.rawValue
    @AppStorage("tile") var tile = 384
    // "same" = next to originals, "folder" = one chosen folder (@Published so the UI updates)
    @Published var outMode: String = UserDefaults.standard.string(forKey: "outMode") ?? "same" {
        didSet { UserDefaults.standard.set(outMode, forKey: "outMode") } }
    @Published var outFolder: String = UserDefaults.standard.string(forKey: "outFolder") ?? "" {
        didSet { UserDefaults.standard.set(outFolder, forKey: "outFolder") } }
    let engine = Engine()

    var outputDir: URL? { outMode == "folder" && !outFolder.isEmpty ? URL(fileURLWithPath: outFolder) : nil }

    func chooseFolder() {
        let p = NSOpenPanel()
        p.canChooseFiles = false; p.canChooseDirectories = true; p.canCreateDirectories = true
        p.allowsMultipleSelection = false; p.prompt = "Choose"; p.message = "Choose the folder for the sharpened images"
        if !outFolder.isEmpty { p.directoryURL = URL(fileURLWithPath: outFolder) }
        NSApp.activate(ignoringOtherApps: true)
        let done: (NSApplication.ModalResponse) -> Void = { [self] r in
            if r == .OK, let u = p.url { outFolder = u.path; outMode = "folder" }
            else if outFolder.isEmpty { outMode = "same" }
        }
        if let w = NSApp.keyWindow ?? NSApp.windows.first(where: { $0.isVisible }) { p.beginSheetModal(for: w, completionHandler: done) }
        else { done(p.runModal()) }
    }

    // resize before sharpening, output type
    @Published var resizeMode = "off"            // off | percent | long
    @Published var resizePercent = 50.0
    @Published var resizeLong = 3000
    @Published var outFormat = "same"            // same | tif | png | jpeg
    @Published var outBits = 0                   // 0 = same as input
    var qualitySet: QualitySet { QualitySet() }
    var tiffMode: TIFFCompression { QualitySet().tiff }
    @Published var autoSave: Bool = UserDefaults.standard.object(forKey: "autoSave") as? Bool ?? true {
        didSet { UserDefaults.standard.set(autoSave, forKey: "autoSave") } }
    var resizeSpec: ResizeSpec {
        switch resizeMode { case "percent": return .percent(resizePercent); case "long": return .longSide(resizeLong); default: return .none }
    }
    func outExt(for src: URL) -> String { outFormat == "same" ? src.pathExtension : outFormat }

    /// The image shown in the preview: the first selected one in list order.
    var primary: Item? { items.first { $0.id == current } }

    // ---- list management
    func add(_ urls: [URL]) {
        let known = Set(items.map { $0.url })
        let new = urls.filter { !known.contains($0) }.map { Item(url: $0) }
        items += new
        if current == nil { current = new.first?.id }
        for item in new {
            let url = item.url, id = item.id
            Task.detached(priority: .utility) {
                let t = Model.thumbnail(url)
                await MainActor.run { if let i = self.items.firstIndex(where: { $0.id == id }) { self.items[i].thumb = t } }
            }
        }
    }
    func addWithPanel() {
        let p = NSOpenPanel(); p.allowedContentTypes = [.tiff, .png, .jpeg, .heic, .webP]; p.allowsMultipleSelection = true
        if p.runModal() == .OK { add(p.urls) }
    }
    func removeSelected() {
        guard !busy else { return }
        let targets: Set<UUID> = ticked.isEmpty ? Set([current].compactMap { $0 }) : ticked
        guard !targets.isEmpty else { return }
        let first = items.firstIndex { targets.contains($0.id) } ?? 0
        items.removeAll { targets.contains($0.id) }
        ticked.subtract(targets)
        current = items.isEmpty ? nil : items[min(first, items.count - 1)].id
    }
    func removeAll() { guard !busy else { return }; items = []; ticked = []; current = nil }

    private func loadSelected() {
        original = nil; result = nil; preview = nil; originalPreview = nil
        guard let item = primary else { status = "No image selected."; return }
        let url = item.url, id = item.id
        Task.detached {
            do {
                let (img, info) = try readImage(url)
                let pv = Model.nsImage(img)
                await MainActor.run {
                    guard self.primary?.id == id else { return }
                    self.original = img; self.info = info; self.preview = pv; self.originalPreview = pv
                    self.status = "\(url.lastPathComponent): \(img.width)×\(img.height), \(info.bits)-bit"
                }
            } catch { await MainActor.run { self.status = "\(error)" } }
        }
    }

    private func setState(_ id: UUID, _ s: Item.State) {
        if let i = items.firstIndex(where: { $0.id == id }) { items[i].state = s }
    }

    // ---- processing
    private func params() -> (Mode, Double, Float, Bool, Precision, Int) {
        (mode, sigma, Float(strength), keepRGB, Precision(rawValue: precision) ?? .float32, tile)
    }

    /// Sharpen the selected image and show the result (Save… to keep it).
    func runSelected() {
        guard let img = original, let item = primary else { return }
        if autoSave && outMode == "folder" && outFolder.isEmpty { status = "Choose an output folder first."; chooseFolder(); return }
        let id = item.id, srcURL = item.url, info = self.info
        busy = true; progress = 0; status = "Working…"; setState(id, .working)
        let (mode, sigma, strength, keep, prec, tile) = params(); let adv = advanced
        let resize = resizeSpec, ext = outFormat, bitsOpt = outBits, qs = qualitySet, tc = tiffMode
        let save = autoSave, outDir = outputDir
        let suffix = mode == .ai ? "_ai" : "_sharp"
        let engine = self.engine
        Task.detached {
            do {
                let out = try engine.process(img, resize: resize, mode: mode, sigma: sigma, strength: strength, keepRGB: keep,
                                             precision: prec, tile: tile, adv: adv) { p in Task { @MainActor in self.progress = p } }
                var saved = "sharpened"
                if save {
                    let dest = Model.uniqueURL(srcURL, suffix: suffix, dir: outDir, ext: ext == "same" ? nil : ext)
                    try writeImage(dest, out, bits: bitsOpt == 0 ? info.bits : bitsOpt, info: outInfo(info, mode, adv), quality: qs.q(dest.pathExtension), tiff: tc)
                    saved = dest.lastPathComponent
                }
                let pv = Model.nsImage(out), msg = saved
                await MainActor.run {
                    self.setState(id, .done(msg))
                    if self.primary?.id == id { self.result = out; self.preview = pv }
                    self.busy = false; self.status = save ? "Saved \(msg)" : "Done. Click Save to keep the result."
                }
            } catch { await MainActor.run { self.setState(id, .failed("\(error)")); self.busy = false; self.status = "\(error)" } }
        }
    }

    /// Sharpen every pending/failed image and write the result next to the original.
    func runAll() { runBatch(items.filter { if case .done = $0.state { return false } else { return true } }) }
    func runSelectedBatch() { runBatch(items.filter { ticked.contains($0.id) }) }

    private func runBatch(_ todo: [Item]) {
        if outMode == "folder" && outFolder.isEmpty { status = "Choose an output folder first."; chooseFolder(); return }
        let outDir = outputDir
        guard !todo.isEmpty else { return }
        busy = true; progress = 0; engine.cancelled = false
        let (mode, sigma, strength, keep, prec, tile) = params(); let adv = advanced
        let resize = resizeSpec, ext = outFormat, bitsOpt = outBits, qs = qualitySet, tc = tiffMode
        let suffix = mode == .ai ? "_ai" : "_sharp"
        let engine = self.engine
        Task.detached {
            for (n, item) in todo.enumerated() {
                if engine.cancelled { break }
                await MainActor.run { self.setState(item.id, .working); self.status = "Image \(n + 1) of \(todo.count): \(item.url.lastPathComponent)" }
                do {
                    let (img, info) = try readImage(item.url)
                    let out = try engine.process(img, resize: resize, mode: mode, sigma: sigma, strength: strength, keepRGB: keep,
                                                 precision: prec, tile: tile, adv: adv) { p in
                        Task { @MainActor in self.progress = (Double(n) + p) / Double(todo.count) }
                    }
                    let dest = Model.uniqueURL(item.url, suffix: suffix, dir: outDir, ext: ext == "same" ? nil : ext)
                    try writeImage(dest, out, bits: bitsOpt == 0 ? info.bits : bitsOpt, info: outInfo(info, mode, adv), quality: qs.q(dest.pathExtension), tiff: tc)
                    await MainActor.run { self.setState(item.id, .done(dest.lastPathComponent)) }
                } catch { await MainActor.run { self.setState(item.id, .failed("\(error)")) } }
            }
            await MainActor.run { self.busy = false; self.progress = 1; self.status = engine.cancelled ? "Stopped." : "Batch finished." }
        }
    }
    func cancel() { engine.cancelled = true; status = "Stopping after this image…" }

    func save() {
        guard let r = result, let src = primary?.url else { return }
        let p = NSSavePanel(); p.allowedContentTypes = [.tiff, .png, .jpeg, .heic, .webP]
        p.nameFieldStringValue = Model.uniqueURL(src, suffix: mode == .ai ? "_ai" : "_sharp", dir: outputDir,
                                                 ext: outFormat == "same" ? nil : outFormat).lastPathComponent
        p.directoryURL = outputDir ?? src.deletingLastPathComponent()
        guard p.runModal() == .OK, let url = p.url else { return }
        do { try writeImage(url, r, bits: outBits == 0 ? info.bits : outBits, info: outInfo(info, mode, advanced), quality: qualitySet.q(url.pathExtension), tiff: tiffMode); status = "Saved \(url.lastPathComponent)" }
        catch { status = "\(error)" }
    }

    /// Small preview made by ImageIO without decoding the whole file.
    nonisolated static func thumbnail(_ url: URL, size: Int = 128) -> NSImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let opts: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                     kCGImageSourceCreateThumbnailWithTransform: true,
                                     kCGImageSourceThumbnailMaxPixelSize: size]
        guard let cg = CGImageSourceCreateThumbnailAtIndex(src, 0, opts as CFDictionary) else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
    }

    nonisolated static func uniqueURL(_ src: URL, suffix: String, dir outDir: URL? = nil, ext newExt: String? = nil) -> URL {
        let dir = outDir ?? src.deletingLastPathComponent(), stem = src.deletingPathExtension().lastPathComponent
        let ext = newExt ?? src.pathExtension
        var u = dir.appendingPathComponent(stem + suffix + "." + ext), n = 2
        while FileManager.default.fileExists(atPath: u.path) {
            u = dir.appendingPathComponent("\(stem)\(suffix) \(n)." + ext); n += 1
        }
        return u
    }

    nonisolated static func nsImage(_ img: FloatImage) -> NSImage? {
        var b = [UInt8](repeating: 255, count: img.width * img.height * 4)
        for i in 0..<(img.width * img.height) {
            for c in 0..<3 { b[4 * i + c] = UInt8(max(0, min(255, (img.data[3 * i + c] * 255).rounded()))) }
        }
        let prov = CGDataProvider(data: Data(b) as CFData)!
        guard let cg = CGImage(width: img.width, height: img.height, bitsPerComponent: 8, bitsPerPixel: 32,
                               bytesPerRow: img.width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                               provider: prov, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
        else { return nil }
        return NSImage(cgImage: cg, size: NSSize(width: img.width, height: img.height))
    }
}

struct ContentView: View {
    @StateObject var m = Model()
    @State var compare = true
    @State var showAdvanced = false
    @AppStorage("tiffCompress") var tiffCompress = true

    var body: some View {
        HSplitView {
            sidebar.frame(minWidth: 210, idealWidth: 380, maxWidth: 760)
            preview.frame(minWidth: 380)
            inspector.frame(minWidth: 280, idealWidth: 300, maxWidth: 340)
        }
        .onAppear {   // files given on the command line: Sharpener.app/Contents/MacOS/Sharpener a.tif b.jpg
            let urls = CommandLine.arguments.dropFirst().filter { !$0.hasPrefix("-") && FileManager.default.fileExists(atPath: $0) }
                .map { URL(fileURLWithPath: $0) }
            if !urls.isEmpty { m.add(urls) }
        }
        .toolbar {
            ToolbarItemGroup(placement: .navigation) {
                Button { m.addWithPanel() } label: { Label("Add Images", systemImage: "plus") }
                    .help("Add images")
                Button { m.removeSelected() } label: { Label("Remove", systemImage: "minus") }
                    .help("Remove the ticked images (or the selected one) from the list")
                    .disabled((m.ticked.isEmpty && m.current == nil) || m.busy)
            }
            ToolbarItemGroup(placement: .primaryAction) {
                Toggle(isOn: $compare) { Label("Compare", systemImage: "square.split.2x1") }
                    .help("Before / after slider: drag across the image").disabled(m.result == nil)
                Button { m.save() } label: { Label("Save", systemImage: "square.and.arrow.down") }
                    .help("Save the current result").disabled(m.result == nil)
                if m.busy { Button { m.cancel() } label: { Label("Stop", systemImage: "stop.fill") } }
            }
        }
        .onDrop(of: [.fileURL], isTargeted: nil) { providers in
            for p in providers {
                _ = p.loadObject(ofClass: URL.self) { url, _ in
                    if let url { DispatchQueue.main.async { m.add([url]) } }
                }
            }
            return true
        }
    }

    // ---------------------------------------------------------- left: image list
    var sidebar: some View {
        VStack(spacing: 0) {
            ScrollView {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 115, maximum: 140), spacing: 8)], spacing: 8) {
                    ForEach(m.items) { item in
                        ThumbCell(item: item, isCurrent: m.current == item.id, isTicked: m.ticked.contains(item.id),
                                  toggleTick: { if m.ticked.contains(item.id) { m.ticked.remove(item.id) } else { m.ticked.insert(item.id) } },
                                  select: { m.current = item.id })
                    }
                }.padding(10)
            }
            .focusable().focusEffectDisabled()
            .onDeleteCommand { m.removeSelected() }
            .overlay {
                if m.items.isEmpty {
                    VStack(spacing: 6) {
                        Image(systemName: "photo.on.rectangle.angled").font(.largeTitle)
                        Text("Drop images here or click +").font(.callout)
                    }.foregroundStyle(.secondary)
                }
            }
            Divider()
            HStack {
                Button("Tick All") { m.ticked = Set(m.items.map { $0.id }) }.disabled(m.items.isEmpty)
                Button("Untick") { m.ticked = [] }.disabled(m.ticked.isEmpty)
                Spacer()
                Button("Remove All") { m.removeAll() }.disabled(m.items.isEmpty || m.busy)
            }.controlSize(.small).padding(8)
        }
    }

    @ViewBuilder func statusLabelUnused(_ s: Item.State) -> some View {
        switch s {
        case .pending: EmptyView()
        case .working: HStack(spacing: 4) { ProgressView().controlSize(.mini); Text("Working…") }.font(.caption).foregroundStyle(.secondary)
        case .done(let t): Label(t, systemImage: "checkmark.circle.fill").font(.caption).foregroundStyle(.green).lineLimit(1)
        case .failed(let t): Label(t, systemImage: "exclamationmark.triangle.fill").font(.caption).foregroundStyle(.red).lineLimit(2)
        }
    }

    // ---------------------------------------------------------------- centre: preview
    var preview: some View {
        ZStack {
            Color(nsColor: .underPageBackgroundColor)
            if let after = m.preview, m.result != nil, compare, let before = m.originalPreview {
                CompareView(before: before, after: after).padding(12)
            } else if let img = m.preview {
                Image(nsImage: img).resizable().scaledToFit().padding(12)
            } else {
                Text("No image selected").foregroundStyle(.secondary)
            }
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            VStack(spacing: 4) {
                if m.busy { ProgressView(value: m.progress) }
                Text(m.status).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }.padding(8).background(.bar)
        }
    }

    // ------------------------------------------------------------ right: settings
    var inspector: some View {
        VStack(spacing: 0) {
            Form {
                Section("Method") {
                    Picker("Method", selection: $m.mode) { ForEach(Mode.allCases) { Text($0.rawValue).tag($0) } }
                        .pickerStyle(.segmented).labelsHidden()
                    if m.mode == .classic {
                        LabeledContent("Blur radius") { Text(String(format: "%.1f px", m.sigma)).monospacedDigit() }
                        Slider(value: $m.sigma, in: 0.5...4)
                        DisclosureGroup("Advanced", isExpanded: $showAdvanced) {
                            Picker("Blur shape", selection: $m.advanced.psf) {
                                Text("Gaussian (lens)").tag(PSFKind.gauss); Text("Disc (out of focus)").tag(PSFKind.disc)
                            }
                            LabeledContent("Passes") { Stepper(value: $m.advanced.iterations, in: 5...100, step: 5) {
                                Text("\(m.advanced.iterations)").monospacedDigit() } }
                                .help("Deconvolution iterations: more = sharper, slower, noisier")
                            LabeledContent("Noise suppression") { Text(String(format: "%.4f", m.advanced.tv)).monospacedDigit() }
                            Slider(value: $m.advanced.tv, in: 0...0.02)
                                .help("Total-variation weight: higher = smoother, less ringing, less detail")
                            Button("Reset") { m.advanced = Advanced() }.controlSize(.small)
                        }
                    } else {
                        LabeledContent("Strength") { Text(String(format: "%.1f", m.strength)).monospacedDigit() }
                        Slider(value: $m.strength, in: 0...3)
                        Toggle("Process colour channels separately", isOn: $m.keepRGB)
                            .help("Black-and-white images are otherwise kept exactly grey")
                        Toggle("Keep 4× enlargement", isOn: $m.advanced.keepScale)
                            .help("Output is four times larger than the input (strength is ignored, DPI is dropped)")
                    }
                }
                Section("Resize before sharpening") {
                    Picker("Resize", selection: $m.resizeMode) {
                        Text("Off").tag("off"); Text("Percent").tag("percent"); Text("Long side").tag("long")
                    }
                    if m.resizeMode == "percent" {
                        LabeledContent("Scale") { HStack { TextField("", value: $m.resizePercent, format: .number)
                            .multilineTextAlignment(.trailing).frame(width: 70); Text("%") } }
                    } else if m.resizeMode == "long" {
                        LabeledContent("Pixels") { HStack { TextField("", value: $m.resizeLong, format: .number)
                            .multilineTextAlignment(.trailing).frame(width: 70); Text("px") } }
                    }
                }
                Section("Output") {
                    Picker("Format", selection: $m.outFormat) {
                        Text("Same as original").tag("same"); Text("TIFF").tag("tif"); Text("PNG").tag("png"); Text("JPEG").tag("jpeg")
                        Text("HEIF (HEIC)").tag("heic"); Text("WebP").tag("webp")
                    }
                    Picker("Bit depth", selection: $m.outBits) {
                        Text("Same as original").tag(0); Text("8-bit").tag(8); Text("16-bit").tag(16)
                    }
                    switch m.outFormat {
                    case "jpeg": QualityRow(key: "q_jpeg")
                    case "heic": QualityRow(key: "q_heic")
                    case "webp": QualityRow(key: "q_webp")
                    case "tif":
                        Toggle("Compress TIFF (lossless)", isOn: $tiffCompress)
                            .help("Deflate compression; the pixels are identical either way")
                    case "same":
                        Text("Quality and TIFF compression follow the defaults for each file type in Settings (⌘,).")
                            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    default: EmptyView()   // PNG is always lossless, nothing to set
                    }
                    Toggle("Save automatically", isOn: $m.autoSave)
                        .help("Also save a single image right after sharpening it (batches always save)")
                    Picker("Save to", selection: $m.outMode) {
                        Text("Next to originals").tag("same"); Text("One folder").tag("folder")
                    }
                    .onChange(of: m.outMode) { _, v in
                        if v == "folder" && m.outFolder.isEmpty { DispatchQueue.main.async { m.chooseFolder() } } }
                    if m.outMode == "folder" {
                        LabeledContent("Folder") {
                            HStack(spacing: 6) {
                                Text(m.outFolder.isEmpty ? "none" : (m.outFolder as NSString).lastPathComponent)
                                    .foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                                    .help(m.outFolder)
                                Button("Choose…") { m.chooseFolder() }
                            }
                        }
                    }
                }
            }
            .formStyle(.grouped)
            Divider()
            VStack(spacing: 8) {
                Button { m.runSelected() } label: { Text("Sharpen This Image").frame(maxWidth: .infinity) }
                    .keyboardShortcut(.return).controlSize(.large).buttonStyle(.borderedProminent)
                    .disabled(m.original == nil || m.busy)
                HStack {
                    Button { m.runSelectedBatch() } label: { Text("Ticked (\(m.ticked.count))").frame(maxWidth: .infinity) }
                        .disabled(m.ticked.isEmpty || m.busy)
                    Button { m.runAll() } label: { Text("All Images").frame(maxWidth: .infinity) }
                        .disabled(m.items.isEmpty || m.busy)
                }
            }.controlSize(.large).padding(12)
        }
    }
}

/// Per-file-type output defaults, read from UserDefaults when a file is written.
struct QualitySet: Sendable {
    var jpeg = UserDefaults.standard.object(forKey: "q_jpeg") as? Int ?? 80
    var heic = UserDefaults.standard.object(forKey: "q_heic") as? Int ?? 80
    var webp = UserDefaults.standard.object(forKey: "q_webp") as? Int ?? 80
    var tiff: TIFFCompression { (UserDefaults.standard.object(forKey: "tiffCompress") as? Bool ?? true) ? .deflate : .none }
    func q(_ ext: String) -> Int {
        switch ext.lowercased() { case "jpg", "jpeg": return jpeg; case "heic", "heif": return heic; case "webp": return webp; default: return 80 }
    }
}

/// Before / after comparison: the original on the left of a draggable divider, the result on the right.
struct CompareView: View {
    let before: NSImage
    let after: NSImage
    @State private var split = 0.5

    var body: some View {
        Image(nsImage: after).resizable().aspectRatio(contentMode: .fit)   // sets the frame to the picture
            .overlay {
                GeometryReader { g in
                    let w = g.size.width, x = w * split
                    ZStack(alignment: .topLeading) {
                        Image(nsImage: before).resizable().frame(width: w, height: g.size.height)
                            .mask(alignment: .leading) { Rectangle().frame(width: x) }
                        Rectangle().fill(.white).frame(width: 2, height: g.size.height)
                            .shadow(color: .black.opacity(0.5), radius: 2).offset(x: x - 1)
                        Image(systemName: "arrow.left.and.right.circle.fill")
                            .font(.system(size: 30)).foregroundStyle(.white, .black.opacity(0.55))
                            .shadow(radius: 2).offset(x: x - 15, y: g.size.height / 2 - 15)
                        label("Before").offset(x: 8, y: 8).opacity(x > 70 ? 1 : 0)
                        label("After").offset(x: w - 62, y: 8).opacity(w - x > 70 ? 1 : 0)
                    }
                    .contentShape(Rectangle())
                    .gesture(DragGesture(minimumDistance: 0).onChanged { v in
                        split = min(1, max(0, v.location.x / max(w, 1))) })
                }
            }
            .clipped()
    }

    private func label(_ t: String) -> some View {
        Text(t).font(.caption.bold()).foregroundStyle(.white)
            .padding(.horizontal, 6).padding(.vertical, 2).background(.black.opacity(0.5), in: Capsule())
    }
}

struct QualityRow: View {
    let key: String
    var label = "Quality"
    @AppStorage var value: Int
    init(key: String, label: String = "Quality") { self.key = key; self.label = label; _value = AppStorage(wrappedValue: 80, key) }
    var body: some View {
        LabeledContent(label) {
            HStack { Slider(value: Binding(get: { Double(value) }, set: { value = Int($0) }), in: 1...100, step: 1)
                Text("\(value)").monospacedDigit().frame(width: 28, alignment: .trailing) }
        }.help("Lower = smaller file, less detail")
    }
}

struct SettingsView: View {
    @AppStorage("precision") var precision = Precision.float32.rawValue
    @AppStorage("tile") var tile = 384
    @AppStorage("tiffCompress") var tiffCompress = true
    var body: some View {
        Form {
            Picker("AI precision", selection: $precision) {
                Text("float16 (~25% faster)").tag(Precision.float16.rawValue)
                Text("bfloat16").tag(Precision.bfloat16.rawValue)
                Text("float32 (best quality, default)").tag(Precision.float32.rawValue)
            }
            Picker("Tile size", selection: $tile) {
                ForEach([128, 256, 384, 512, 1024, 2048], id: \.self) { Text("\($0) px").tag($0) }
            }
            Section("Default quality per file type") {
                QualityRow(key: "q_jpeg", label: "JPEG")
                QualityRow(key: "q_heic", label: "HEIF (HEIC)")
                QualityRow(key: "q_webp", label: "WebP (100 = lossless)")
                Toggle("Compress TIFF (lossless)", isOn: $tiffCompress)
                Text("Used when the format is \"Same as original\", and as the starting value when you pick a format. PNG is always lossless.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Text("Larger tiles avoid tile seams (no quality loss) but need much more memory; 1024+ wants 32 GB or more.")
                .font(.caption).fixedSize(horizontal: false, vertical: true)
        }.padding().frame(width: 420)
    }
}

struct AboutCommand: Commands {
    @Environment(\.openWindow) var openWindow
    var body: some Commands {
        CommandGroup(replacing: .appInfo) { Button("About Sharpener") { openWindow(id: "about") } }
    }
}

struct AboutView: View {
    /// The licence text is hard-wrapped for files; re-flow each paragraph for the window.
    static let text = licenseText.components(separatedBy: "\n\n")
        .map { $0.replacingOccurrences(of: "\n", with: " ") }.joined(separator: "\n\n")
    var body: some View {
        HStack(alignment: .top, spacing: 16) {
            Image(nsImage: NSApplication.shared.applicationIconImage).resizable().frame(width: 72, height: 72)
            VStack(alignment: .leading, spacing: 8) {
                Text("Sharpener").font(.title.bold())
                Text("Version \(appVersion)").font(.callout).foregroundStyle(.secondary)
                Text("Sharpen slightly out-of-focus photos (Swift + MLX)").foregroundStyle(.secondary)
                ScrollView { Text(Self.text).font(.callout).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading).padding(8) }
                    .frame(width: 520, height: 340).background(.background.secondary).cornerRadius(6)
            }
        }.padding(20)
    }
}

/// One thumbnail in the image grid: tick box inside, file name on hover, status badge.
struct ThumbCell: View {
    let item: Item
    let isCurrent: Bool
    let isTicked: Bool
    let toggleTick: () -> Void
    let select: () -> Void
    @State private var hover = false

    var body: some View {
        Color.clear
            .aspectRatio(1, contentMode: .fit)
            .background(RoundedRectangle(cornerRadius: 8).fill(.quaternary))
            .overlay { if let t = item.thumb { Image(nsImage: t).resizable().scaledToFill() } }
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(alignment: .topLeading) {
            Button(action: toggleTick) {
                Image(systemName: isTicked ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 22))
                    .symbolRenderingMode(isTicked ? .multicolor : .monochrome)
                    .foregroundStyle(isTicked ? Color.accentColor : Color.white)
                    .shadow(color: .black.opacity(0.6), radius: 2)
            }.buttonStyle(.plain).padding(6).help("Tick for batch / remove")
        }
        .overlay(alignment: .bottomTrailing) { badge.padding(6) }
        .overlay(alignment: .bottom) {
            if hover {
                Text(item.url.lastPathComponent).font(.caption).lineLimit(2).truncationMode(.middle)
                    .padding(.horizontal, 6).padding(.vertical, 4).frame(maxWidth: .infinity)
                    .background(.ultraThinMaterial)
            }
        }
        .overlay(RoundedRectangle(cornerRadius: 8).strokeBorder(Color.accentColor, lineWidth: isCurrent ? 3 : 0))
        .contentShape(RoundedRectangle(cornerRadius: 8))
        .onTapGesture(perform: select)
        .onHover { hover = $0 }
        .help(helpText)
    }

    var helpText: String {
        if case .failed(let m) = item.state { return item.url.lastPathComponent + "\n" + m }
        if case .done(let m) = item.state { return item.url.lastPathComponent + "\nSaved: " + m }
        return item.url.lastPathComponent
    }

    @ViewBuilder var badge: some View {
        switch item.state {
        case .pending: EmptyView()
        case .working: ProgressView().controlSize(.small).padding(4).background(.ultraThinMaterial, in: Circle())
        case .done: Image(systemName: "checkmark.circle.fill").font(.system(size: 20)).foregroundStyle(.white, .green)
        case .failed: Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 20)).foregroundStyle(.white, .red)
        }
    }
}

import CoreML
import Dispatch
import Foundation
import NNC

private let kCoreMLHeader: [UInt8] = [
  0xf6, 0x01, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x67, 0x65, 0x6e, 0x65, 0x72, 0x69, 0x63, 0x0a, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
  0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3d, 0x00, 0x00, 0x00
]
private let kCoreMLTrailer: [UInt8] = [
  0xf6, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00
]
private let kCoreMLMetaField: [UInt8] = [
  0xa2, 0x06, 0xa0, 0x01, 0xa2, 0x06, 0x3a, 0x0a, 0x2c, 0x63, 0x6f, 0x6d, 0x2e, 0x67, 0x69, 0x74,
  0x68, 0x75, 0x62, 0x2e, 0x61, 0x70, 0x70, 0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x72, 0x65, 0x6d, 0x6c,
  0x74, 0x6f, 0x6f, 0x6c, 0x73, 0x2e, 0x63, 0x6f, 0x6e, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e,
  0x5f, 0x64, 0x61, 0x74, 0x65, 0x12, 0x0a, 0x32, 0x30, 0x32, 0x36, 0x2d, 0x30, 0x34, 0x2d, 0x30,
  0x38, 0xa2, 0x06, 0x32, 0x0a, 0x23, 0x63, 0x6f, 0x6d, 0x2e, 0x67, 0x69, 0x74, 0x68, 0x75, 0x62,
  0x2e, 0x61, 0x70, 0x70, 0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x72, 0x65, 0x6d, 0x6c, 0x74, 0x6f, 0x6f,
  0x6c, 0x73, 0x2e, 0x73, 0x6f, 0x75, 0x72, 0x63, 0x65, 0x12, 0x0b, 0x6d, 0x69, 0x6c, 0x69, 0x6e,
  0x74, 0x65, 0x72, 0x6e, 0x61, 0x6c, 0xa2, 0x06, 0x2b, 0x0a, 0x24, 0x63, 0x6f, 0x6d, 0x2e, 0x67,
  0x69, 0x74, 0x68, 0x75, 0x62, 0x2e, 0x61, 0x70, 0x70, 0x6c, 0x65, 0x2e, 0x63, 0x6f, 0x72, 0x65,
  0x6d, 0x6c, 0x74, 0x6f, 0x6f, 0x6c, 0x73, 0x2e, 0x76, 0x65, 0x72, 0x73, 0x69, 0x6f, 0x6e, 0x12,
  0x03, 0x39, 0x2e, 0x30
]

private func appendUvarint(_ d: inout Data, _ v: UInt64) {
  var val = v
  repeat {
    var b = UInt8(val & 0x7f)
    val >>= 7
    if val != 0 { b |= 0x80 }
    d.append(b)
  } while val != 0
}

private func appendFeatureEntry(_ payload: inout Data, tag: UInt8, name: String, shape: [Int], dtype: UInt64) {
  var dims = Data()
  for s in shape { appendUvarint(&dims, UInt64(s)) }
  var nested = Data([0x0a, UInt8(dims.count)])
  nested.append(dims)
  nested.append(0x10)
  appendUvarint(&nested, dtype)
  var inner = Data([0x2a, UInt8(nested.count)])
  inner.append(nested)
  let nameData = Data(name.utf8)
  var body = Data([0x0a, UInt8(nameData.count)])
  body.append(nameData)
  body.append(contentsOf: [0x1a, UInt8(inner.count)])
  body.append(inner)
  payload.append(tag)
  payload.append(UInt8(body.count))
  payload.append(body)
}

private func buildCoreMLData(inShape: [Int], outShape: [Int]) -> Data {
  var payload = Data()
  appendFeatureEntry(&payload, tag: 0x0a, name: "z", shape: inShape, dtype: 0x10010)
  appendFeatureEntry(&payload, tag: 0x52, name: "out", shape: outShape, dtype: 0x10010)
  payload.append(contentsOf: kCoreMLMetaField)
  var out = Data(kCoreMLHeader)
  var plen = UInt64(payload.count).littleEndian
  withUnsafeBytes(of: &plen) { out.replaceSubrange(0x4b..<0x53, with: $0) }
  out.append(payload)
  out.append(contentsOf: kCoreMLTrailer)
  return out
}

private final class WeightBlobWriter {
  var data = Data(count: 64)
  var count: UInt32 = 0
  func add(_ bytes: Data) -> UInt64 {
    let rem = data.count & 63
    if rem != 0 { data.append(Data(count: 64 - rem)) }
    let hdrOff = UInt64(data.count)
    var hdr = Data(count: 64)
    hdr.withUnsafeMutableBytes { raw in
      let p = raw.baseAddress!
      p.storeBytes(of: UInt32(0xdeadbeef).littleEndian, toByteOffset: 0, as: UInt32.self)
      p.storeBytes(of: UInt32(1).littleEndian, toByteOffset: 4, as: UInt32.self)
      p.storeBytes(of: UInt64(bytes.count).littleEndian, toByteOffset: 8, as: UInt64.self)
      p.storeBytes(of: UInt64(hdrOff + 64).littleEndian, toByteOffset: 16, as: UInt64.self)
    }
    data.append(hdr)
    data.append(bytes)
    count += 1
    return hdrOff
  }
  func finalize() -> Data {
    let rem = data.count & 63
    if rem != 0 { data.append(Data(count: 64 - rem)) }
    data.withUnsafeMutableBytes { raw in
      let p = raw.baseAddress!
      p.storeBytes(of: count.littleEndian, toByteOffset: 0, as: UInt32.self)
      p.storeBytes(of: UInt32(2).littleEndian, toByteOffset: 4, as: UInt32.self)
    }
    return data
  }
}

private func buildManifestJSON() -> Data {
  let mid = UUID().uuidString
  let wid = UUID().uuidString
  let obj: [String: Any] = [
    "fileFormatVersion": "1.0.0",
    "itemInfoEntries": [
      mid: ["author": "com.apple.CoreML", "description": "CoreML Model Specification", "name": "model", "path": "model.mil"],
      wid: ["author": "com.apple.CoreML", "description": "CoreML Model Weights", "name": "weights", "path": "weights"],
    ],
    "rootModelIdentifier": mid,
  ]
  return (try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted])) ?? Data()
}

private func buildMetadataJSON(inShape: [Int], outShape: [Int], hist: [String: Int]) -> Data {
  func schema(_ name: String, _ shp: [Int]) -> [String: Any] {
    let list = shp.map { String($0) }.joined(separator: ", ")
    return [
      "hasDynamicDimension": false, "name": name, "dataType": "Float16",
      "formattedType": "MultiArray (Float16, [\(list)])", "shape": "[\(list)]", "isOptional": false,
    ]
  }
  let root: [String: Any] = [
    "metadataOutputVersion": "3.0",
    "inputSchema": [schema("z", inShape)],
    "outputSchema": [schema("out", outShape)],
    "modelParameters": [] as [Any],
    "specificationVersion": 10,
    "mlProgramOperationTypeHistogram": hist,
    "computePrecision": "Float16",
    "isUpdatable": "0",
    "stateSchema": [] as [Any],
    "availability": ["macOS": "16.0", "tvOS": "19.0", "visionOS": "3.0", "watchOS": "12.0", "iOS": "19.0", "macCatalyst": "19.0"],
    "modelType": ["name": "MLModelType_mlProgram"],
    "userDefinedMetadata": ["com.github.apple.coremltools.version": "9.0", "com.github.apple.coremltools.source": "milinternal"],
    "generatedClassName": "wan_vae",
    "method": "predict",
  ]
  return (try? JSONSerialization.data(withJSONObject: [root], options: [.prettyPrinted])) ?? Data()
}

private final class WanVAEMILBuilder {
  var mil = ""
  let blobs = WeightBlobWriter()
  var vid = 0
  var convCount = 0
  var matmulCount = 0
  var softmaxCount = 0
  var siluCount = 0

  func next(_ prefix: String) -> String { vid += 1; return "\(prefix)_\(vid)" }

  func addBlobConst(_ shape: [Int], _ data: Data, _ prefix: String) -> String {
    let off = blobs.add(data)
    let nm = next(prefix)
    let shp = shape.map { String($0) }.joined(separator: ",")
    mil += "        tensor<fp16, [\(shp)]> \(nm) = const()[name = string(\"\(nm)\"), val = tensor<fp16, [\(shp)]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(\(off))))];\n"
    return nm
  }

  func emitConv(_ x: String, _ inC: Int, _ outC: Int, _ k: Int, _ pad: Int, _ H: Int, _ W: Int, _ wData: Data, _ bData: Data) -> String {
    let wn = addBlobConst([outC, inC, k, k], wData, "cw")
    let bn = addBlobConst([outC], bData, "cb")
    let yn = next("cv")
    let pName = pad == 0 ? "p0" : "p1"
    let ptName = pad == 0 ? "ptv" : "ptc"
    mil += "        tensor<fp16, [1,\(outC),\(H),\(W)]> \(yn) = conv(bias = \(bn), dilations = d11, groups = cgrp, pad = \(pName), pad_type = \(ptName), strides = s11, weight = \(wn), x = \(x))[name = string(\"\(yn)\")];\n"
    convCount += 1
    return yn
  }

  func emitRMSNorm(_ x: String, _ C: Int, _ H: Int, _ W: Int, _ gData: Data) -> String {
    let gn = addBlobConst([1, C, 1, 1], gData, "ng")
    let x2 = next("sq"); let mn = next("mn"); let ad = next("ad"); let rs = next("rs"); let nm = next("nm"); let sc = next("sc")
    mil += "        tensor<fp16, [1,\(C),\(H),\(W)]> \(x2) = mul(x = \(x), y = \(x))[name = string(\"\(x2)\")];\n"
    mil += "        tensor<fp16, [1,1,\(H),\(W)]> \(mn) = reduce_mean(axes = ax1, keep_dims = tr, x = \(x2))[name = string(\"\(mn)\")];\n"
    mil += "        tensor<fp16, [1,1,\(H),\(W)]> \(ad) = add(x = \(mn), y = eps)[name = string(\"\(ad)\")];\n"
    mil += "        tensor<fp16, [1,1,\(H),\(W)]> \(rs) = rsqrt(x = \(ad))[name = string(\"\(rs)\")];\n"
    mil += "        tensor<fp16, [1,\(C),\(H),\(W)]> \(nm) = mul(x = \(x), y = \(rs))[name = string(\"\(nm)\")];\n"
    mil += "        tensor<fp16, [1,\(C),\(H),\(W)]> \(sc) = mul(x = \(nm), y = \(gn))[name = string(\"\(sc)\")];\n"
    return sc
  }

  func emitSilu(_ x: String, _ C: Int, _ H: Int, _ W: Int) -> String {
    let yn = next("si")
    mil += "        tensor<fp16, [1,\(C),\(H),\(W)]> \(yn) = silu(x = \(x))[name = string(\"\(yn)\")];\n"
    siluCount += 1
    return yn
  }

  func emitAdd(_ a: String, _ b: String, _ C: Int, _ H: Int, _ W: Int) -> String {
    let yn = next("ad")
    mil += "        tensor<fp16, [1,\(C),\(H),\(W)]> \(yn) = add(x = \(a), y = \(b))[name = string(\"\(yn)\")];\n"
    return yn
  }

  func emitUpsample(_ x: String, _ C: Int, _ H: Int, _ W: Int) -> String {
    let yn = next("up")
    mil += "        tensor<fp16, [1,\(C),\(H * 2),\(W * 2)]> \(yn) = upsample_nearest_neighbor(scale_factor_height = sc2, scale_factor_width = sc2, x = \(x))[name = string(\"\(yn)\")];\n"
    return yn
  }

  func emitAttn(_ x: String, _ C: Int, _ H: Int, _ W: Int, _ gData: Data, _ qw: Data, _ qb: Data, _ kw: Data, _ kb: Data, _ vw: Data, _ vb: Data, _ pw: Data, _ pb: Data) -> String {
    let n = emitRMSNorm(x, C, H, W, gData)
    let q1 = emitConv(n, C, C, 1, 0, H, W, qw, qb)
    let k1 = emitConv(n, C, C, 1, 0, H, W, kw, kb)
    let v1 = emitConv(n, C, C, 1, 0, H, W, vw, vb)
    let hw = H * W
    let scVal = String(format: "%.8f", 1.0 / Double(C).squareRoot())
    let sc = next("as"); let shwc = next("s3a"); let schW = next("s3b"); let sh4 = next("s4a"); let sk4 = next("s4b"); let s4out = next("s4c")
    mil += "        fp16 \(sc) = const()[name = string(\"\(sc)\"), val = fp16(\(scVal))];\n"
    mil += "        tensor<int32, [3]> \(schW) = const()[name = string(\"\(schW)\"), val = tensor<int32, [3]>([1,\(C),\(hw)])];\n"
    mil += "        tensor<int32, [3]> \(shwc) = const()[name = string(\"\(shwc)\"), val = tensor<int32, [3]>([1,\(hw),\(C)])];\n"
    mil += "        tensor<int32, [4]> \(sh4) = const()[name = string(\"\(sh4)\"), val = tensor<int32, [4]>([1,1,\(hw),\(C)])];\n"
    mil += "        tensor<int32, [4]> \(sk4) = const()[name = string(\"\(sk4)\"), val = tensor<int32, [4]>([1,1,\(C),\(hw)])];\n"
    mil += "        tensor<int32, [4]> \(s4out) = const()[name = string(\"\(s4out)\"), val = tensor<int32, [4]>([1,\(C),\(H),\(W)])];\n"
    let q3 = next("q3"); let qt = next("qt"); let q4 = next("q4")
    let k3 = next("k3"); let k4 = next("k4"); let ks = next("ks")
    let v3 = next("v3"); let vt = next("vt"); let v4 = next("v4")
    mil += "        tensor<fp16, [1,\(C),\(hw)]> \(q3) = reshape(shape = \(schW), x = \(q1))[name = string(\"\(q3)\")];\n"
    mil += "        tensor<fp16, [1,\(hw),\(C)]> \(qt) = transpose(perm = p_att, x = \(q3))[name = string(\"\(qt)\")];\n"
    mil += "        tensor<fp16, [1,1,\(hw),\(C)]> \(q4) = reshape(shape = \(sh4), x = \(qt))[name = string(\"\(q4)\")];\n"
    mil += "        tensor<fp16, [1,\(C),\(hw)]> \(k3) = reshape(shape = \(schW), x = \(k1))[name = string(\"\(k3)\")];\n"
    mil += "        tensor<fp16, [1,1,\(C),\(hw)]> \(k4) = reshape(shape = \(sk4), x = \(k3))[name = string(\"\(k4)\")];\n"
    mil += "        tensor<fp16, [1,1,\(C),\(hw)]> \(ks) = mul(x = \(k4), y = \(sc))[name = string(\"\(ks)\")];\n"
    mil += "        tensor<fp16, [1,\(C),\(hw)]> \(v3) = reshape(shape = \(schW), x = \(v1))[name = string(\"\(v3)\")];\n"
    mil += "        tensor<fp16, [1,\(hw),\(C)]> \(vt) = transpose(perm = p_att, x = \(v3))[name = string(\"\(vt)\")];\n"
    mil += "        tensor<fp16, [1,1,\(hw),\(C)]> \(v4) = reshape(shape = \(sh4), x = \(vt))[name = string(\"\(v4)\")];\n"
    let szFull = next("szf")
    mil += "        tensor<int32, [4]> \(szFull) = const()[name = string(\"\(szFull)\"), val = tensor<int32, [4]>([1,1,128,\(C)])];\n"
    var slices = [String]()
    var off = 0
    while off < hw {
      let cur = min(128, hw - off)
      var szn = szFull
      if cur < 128 {
        szn = next("szt")
        mil += "        tensor<int32, [4]> \(szn) = const()[name = string(\"\(szn)\"), val = tensor<int32, [4]>([1,1,\(cur),\(C)])];\n"
      }
      let bg = next("bg"); let qi = next("qi"); let si = next("si"); let pi = next("pi"); let oi = next("oi")
      mil += "        tensor<int32, [4]> \(bg) = const()[name = string(\"\(bg)\"), val = tensor<int32, [4]>([0,0,\(off),0])];\n"
      mil += "        tensor<fp16, [1,1,\(cur),\(C)]> \(qi) = slice_by_size(begin = \(bg), size = \(szn), x = \(q4))[name = string(\"\(qi)\")];\n"
      mil += "        tensor<fp16, [1,1,\(cur),\(hw)]> \(si) = matmul(transpose_x = fls, transpose_y = fls, x = \(qi), y = \(ks))[name = string(\"\(si)\")];\n"
      mil += "        tensor<fp16, [1,1,\(cur),\(hw)]> \(pi) = softmax(axis = sax, x = \(si))[name = string(\"\(pi)\")];\n"
      mil += "        tensor<fp16, [1,1,\(cur),\(C)]> \(oi) = matmul(transpose_x = fls, transpose_y = fls, x = \(pi), y = \(v4))[name = string(\"\(oi)\")];\n"
      slices.append(oi)
      matmulCount += 2; softmaxCount += 1; off += 128
    }
    let oc = next("oc"); let o3 = next("o3"); let ot = next("ot"); let o4 = next("o4")
    mil += "        tensor<fp16, [1,1,\(hw),\(C)]> \(oc) = concat(axis = cax2, interleave = fls, values = (\(slices.joined(separator: ", "))))[name = string(\"\(oc)\")];\n"
    mil += "        tensor<fp16, [1,\(hw),\(C)]> \(o3) = reshape(shape = \(shwc), x = \(oc))[name = string(\"\(o3)\")];\n"
    mil += "        tensor<fp16, [1,\(C),\(hw)]> \(ot) = transpose(perm = p_att, x = \(o3))[name = string(\"\(ot)\")];\n"
    mil += "        tensor<fp16, [1,\(C),\(H),\(W)]> \(o4) = reshape(shape = \(s4out), x = \(ot))[name = string(\"\(o4)\")];\n"
    let prj = emitConv(o4, C, C, 1, 0, H, W, pw, pb)
    return emitAdd(x, prj, C, H, W)
  }
}

enum WanVAECoreML {
  private static let lock = NSLock()
  private static var modelCache = [String: MLModel]()

  private static func logErr(_ msg: String) {
    if let d = ("VAE-ANE-ERR: " + msg + "\n").data(using: .utf8) { FileHandle.standardError.write(d) }
  }

  private static func fnv1a64(_ s: String) -> String {
    var h: UInt64 = 14695981039346656037
    for b in s.utf8 { h ^= UInt64(b); h = h &* 1099511628211 }
    return String(format: "%016llx", h)
  }

  private static func buildAndCompile(
    cacheURL: URL, filePath: String, zGPU: DynamicGraph.Tensor<Float16>,
    height: Int, width: Int, outputChannels: Int
  ) -> MLModel? {
    let fm = FileManager.default
    let milURL = cacheURL.appendingPathComponent("model.mil")
    let wtURL = cacheURL.appendingPathComponent("weights/weight.bin")
    if !fm.fileExists(atPath: milURL.path) || !fm.fileExists(atPath: wtURL.path) {
      let (mapper, dec) = WanDecoderCausal3D(
        channels: [96, 192, 384, 384], numRepeat: 2, startWidth: width, startHeight: height,
        startDepth: 1, paddingFinalConvLayer: true, wan22: false, outputChannels: outputChannels,
        highPrecisionFinalNorm: false, usesFlashAttention: false, format: .NHWC)
      dec.maxConcurrency = .limit(4)
      dec.compile(inputs: zGPU)
      let mapping = mapper(.generativeModels)
      let b = WanVAEMILBuilder()
      b.mil = """
      program(1.3)
      [buildInfo = dict<string, string>({{"coremlc-component-MIL", "3510.2.1"}, {"coremlc-version", "3505.4.1"}, {"coremltools-component-milinternal", ""}, {"coremltools-version", "9.0"}})]
      {
          func main<ios19>(tensor<fp16, [1, \(height), \(width), 16]> z) {
              bool fls = const()[name = string("fls"), val = bool(false)];
              bool tr = const()[name = string("tr"), val = bool(true)];
              int32 cgrp = const()[name = string("cgrp"), val = int32(1)];
              int32 cax2 = const()[name = string("cax2"), val = int32(2)];
              int32 sax = const()[name = string("sax"), val = int32(3)];
              tensor<int32, [1]> ax1 = const()[name = string("ax1"), val = tensor<int32, [1]>([1])];
              tensor<int32, [2]> d11 = const()[name = string("d11"), val = tensor<int32, [2]>([1, 1])];
              tensor<int32, [2]> s11 = const()[name = string("s11"), val = tensor<int32, [2]>([1, 1])];
              tensor<int32, [4]> p0 = const()[name = string("p0"), val = tensor<int32, [4]>([0, 0, 0, 0])];
              tensor<int32, [4]> p1 = const()[name = string("p1"), val = tensor<int32, [4]>([1, 1, 1, 1])];
              string ptv = const()[name = string("ptv"), val = string("valid")];
              string ptc = const()[name = string("ptc"), val = string("custom")];
              fp16 eps = const()[name = string("eps"), val = fp16(0.000001)];
              fp32 sc2 = const()[name = string("sc2"), val = fp32(2.0)];
              tensor<int32, [4]> p_in = const()[name = string("p_in"), val = tensor<int32, [4]>([0, 3, 1, 2])];
              tensor<int32, [4]> p_out = const()[name = string("p_out"), val = tensor<int32, [4]>([0, 2, 3, 1])];
              tensor<int32, [3]> p_att = const()[name = string("p_att"), val = tensor<int32, [3]>([0, 2, 1])];
              tensor<fp16, [1, 16, \(height), \(width)]> xin = transpose(perm = p_in, x = z)[name = string("xin")];

      """
      var ok = true
      zGPU.graph.openStore(filePath, flags: .readOnly, externalStore: TensorData.externalStore(filePath: filePath)) { store in
        func blob(_ key: String, idx: Int = 0, cnt: Int, is3D: Bool = false, sliceOut: (Int, Int)? = nil) -> Data? {
          guard let names = mapping[key], idx < names.count else { logErr("map \(key)"); return nil }
          guard let raw = store.read("__decoder__[\(names[idx])]", kind: .CPU, codec: [.jit, .externalData]) else {
            logErr("read \(names[idx])"); return nil
          }
          var t = Tensor<Float16>(from: raw).toCPU()
          let n = t.shape.reduce(1, *)
          if is3D {
            if let (oc, ic) = sliceOut {
              let diskOut = n / (ic * 27)
              if n == diskOut * ic * 27 && diskOut >= oc {
                t = t.reshaped(.NCHW(diskOut * ic, 3, 3, 3))[0..<(oc * ic), 2..<3, 0..<3, 0..<3].contiguous()
              } else if n >= oc * ic * 9 {
                t = t.reshaped(.NC(n / 9, 9))[0..<(oc * ic), 0..<9].contiguous()
              } else { logErr("shape \(key) \(n)"); return nil }
            } else {
              if n == cnt * 3 {
                let p = n / 27
                t = t.reshaped(.NCHW(p, 3, 3, 3))[0..<p, 2..<3, 0..<3, 0..<3].contiguous()
              } else if n != cnt { logErr("shape \(key) \(n)!=\(cnt)"); return nil }
            }
          } else if let (oc, _) = sliceOut {
            if n < oc { logErr("shape \(key) \(n)<\(oc)"); return nil }
            if n > oc { t = t.reshaped(.NC(1, n))[0..<1, 0..<oc].contiguous() }
          } else if n != cnt { logErr("shape \(key) \(n)!=\(cnt)"); return nil }
          return t.withUnsafeBytes { Data($0.prefix(cnt * 2)) }
        }
        func resnet(_ pfx: String, _ x: String, _ inC: Int, _ outC: Int, _ H: Int, _ W: Int, _ sc: Bool) -> String? {
          guard let g1 = blob("\(pfx).residual.0.gamma", cnt: inC),
                let w1 = blob("\(pfx).residual.2.weight", cnt: outC * inC * 9, is3D: true),
                let b1 = blob("\(pfx).residual.2.bias", cnt: outC),
                let g2 = blob("\(pfx).residual.3.gamma", cnt: outC),
                let w2 = blob("\(pfx).residual.6.weight", cnt: outC * outC * 9, is3D: true),
                let b2 = blob("\(pfx).residual.6.bias", cnt: outC) else { return nil }
          var h = b.emitRMSNorm(x, inC, H, W, g1); h = b.emitSilu(h, inC, H, W); h = b.emitConv(h, inC, outC, 3, 1, H, W, w1, b1)
          h = b.emitRMSNorm(h, outC, H, W, g2); h = b.emitSilu(h, outC, H, W); h = b.emitConv(h, outC, outC, 3, 1, H, W, w2, b2)
          var r = x
          if sc {
            guard let ws = blob("\(pfx).shortcut.weight", cnt: outC * inC),
                  let bs = blob("\(pfx).shortcut.bias", cnt: outC) else { return nil }
            r = b.emitConv(x, inC, outC, 1, 0, H, W, ws, bs)
          }
          return b.emitAdd(r, h, outC, H, W)
        }
        guard let pqw = blob("conv2.weight", cnt: 256), let pqb = blob("conv2.bias", cnt: 16),
              let ciw = blob("decoder.conv1.weight", cnt: 384 * 16 * 9, is3D: true),
              let cib = blob("decoder.conv1.bias", cnt: 384) else { ok = false; return }
        var cur = b.emitConv("xin", 16, 16, 1, 0, height, width, pqw, pqb)
        cur = b.emitConv(cur, 16, 384, 3, 1, height, width, ciw, cib)
        guard let m0 = resnet("decoder.middle.0", cur, 384, 384, height, width, false) else { ok = false; return }
        guard let ag = blob("decoder.middle.1.norm.gamma", cnt: 384),
              let qw = blob("decoder.middle.1.to_qkv.weight", idx: 0, cnt: 384 * 384),
              let kw = blob("decoder.middle.1.to_qkv.weight", idx: 1, cnt: 384 * 384),
              let vw = blob("decoder.middle.1.to_qkv.weight", idx: 2, cnt: 384 * 384),
              let qb = blob("decoder.middle.1.to_qkv.bias", idx: 0, cnt: 384),
              let kb = blob("decoder.middle.1.to_qkv.bias", idx: 1, cnt: 384),
              let vb = blob("decoder.middle.1.to_qkv.bias", idx: 2, cnt: 384),
              let pw = blob("decoder.middle.1.proj.weight", cnt: 384 * 384),
              let pb = blob("decoder.middle.1.proj.bias", cnt: 384) else { ok = false; return }
        cur = b.emitAttn(m0, 384, height, width, ag, qw, qb, kw, kb, vw, vb, pw, pb)
        guard let m2 = resnet("decoder.middle.2", cur, 384, 384, height, width, false) else { ok = false; return }
        cur = m2
        let chs = [96, 192, 384, 384]
        var prevC = 384, curH = height, curW = width, k = 0
        for i in stride(from: 3, through: 0, by: -1) {
          let ch = chs[i]
          for _ in 0..<3 {
            guard let nxt = resnet("decoder.upsamples.\(k)", cur, prevC, ch, curH, curW, prevC != ch) else { ok = false; return }
            cur = nxt; prevC = ch; k += 1
          }
          if i > 0 {
            let nextC = ch / 2
            cur = b.emitUpsample(cur, ch, curH, curW); curH *= 2; curW *= 2
            guard let uw = blob("decoder.upsamples.\(k).resample.1.weight", cnt: nextC * ch * 9),
                  let ub = blob("decoder.upsamples.\(k).resample.1.bias", cnt: nextC) else { ok = false; return }
            cur = b.emitConv(cur, ch, nextC, 3, 1, curH, curW, uw, ub); prevC = nextC; k += 1
          }
        }
        guard let ng = blob("decoder.head.0.gamma", cnt: 96),
              let ow = blob("decoder.head.2.weight", cnt: outputChannels * 96 * 9, is3D: true, sliceOut: (outputChannels, 96)),
              let ob = blob("decoder.head.2.bias", cnt: outputChannels, sliceOut: (outputChannels, 1)) else { ok = false; return }
        cur = b.emitRMSNorm(cur, 96, curH, curW, ng); cur = b.emitSilu(cur, 96, curH, curW)
        cur = b.emitConv(cur, 96, outputChannels, 3, 1, curH, curW, ow, ob)
        b.mil += "        tensor<fp16, [1,\(curH),\(curW),\(outputChannels)]> out = transpose(perm = p_out, x = \(cur))[name = string(\"out\")];\n    } -> (out);\n}\n"
      }
      guard ok else { return nil }
      let tmpURL = cacheURL.deletingLastPathComponent().appendingPathComponent(UUID().uuidString + ".mlmodelc")
      let wDir = tmpURL.appendingPathComponent("weights")
      do {
        try fm.createDirectory(at: wDir, withIntermediateDirectories: true)
        let inS = [1, height, width, 16], outS = [1, height * 8, width * 8, outputChannels]
        try buildCoreMLData(inShape: inS, outShape: outS).write(to: tmpURL.appendingPathComponent("coremldata.bin"))
        try Data(b.mil.utf8).write(to: tmpURL.appendingPathComponent("model.mil"))
        try buildMetadataJSON(inShape: inS, outShape: outS, hist: ["Ios18.conv": b.convCount, "Ios18.matmul": b.matmulCount, "Ios15.softmax": b.softmaxCount, "Ios15.silu": b.siluCount]).write(to: tmpURL.appendingPathComponent("metadata.json"))
        try buildManifestJSON().write(to: tmpURL.appendingPathComponent("Manifest.json"))
        try b.blobs.finalize().write(to: tmpURL.appendingPathComponent("weights/weight.bin"))
        try? fm.removeItem(at: cacheURL)
        try fm.moveItem(at: tmpURL, to: cacheURL)
      } catch { try? fm.removeItem(at: tmpURL); logErr("\(error)"); return nil }
    }
    do {
      let cfg = MLModelConfiguration(); cfg.computeUnits = .cpuAndNeuralEngine
      return try MLModel(contentsOf: cacheURL, configuration: cfg)
    } catch { logErr("\(error)"); try? fm.removeItem(at: cacheURL); return nil }
  }

  static func decode<FloatType: TensorNumeric & BinaryFloatingPoint>(
    z: DynamicGraph.Tensor<FloatType>, filePath: String,
    height: Int, width: Int, outputChannels: Int
  ) -> DynamicGraph.Tensor<FloatType>? {
    if let m = ProcessInfo.processInfo.environment["DTO_ANE_MODE"], Int(m) == 2 { return nil }
    guard height * width <= 16384, outputChannels == 3 || outputChannels == 4 else { return nil }
    let fsz = (try? FileManager.default.attributesOfItem(atPath: filePath)[.size] as? UInt64) ?? 0
    let key = "\(fnv1a64(filePath))_\(fsz)_\(height)x\(width)_\(outputChannels)_v1"
    var loadMs: UInt64 = 0
    lock.lock()
    var mdl = modelCache[key]
    lock.unlock()
    if mdl == nil {
      let t0 = DispatchTime.now().uptimeNanoseconds
      let cacheDir = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0].appendingPathComponent("dto_ane_vae")
      try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
      let dir = cacheDir.appendingPathComponent("\(key).mlmodelc")
      let zF16 = DynamicGraph.Tensor<Float16>(from: z)
      guard let built = buildAndCompile(cacheURL: dir, filePath: filePath, zGPU: zF16, height: height, width: width, outputChannels: outputChannels) else { return nil }
      loadMs = (DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000
      lock.lock(); modelCache[key] = built; lock.unlock()
      mdl = built
    }
    guard let model = mdl else { return nil }
    return autoreleasepool {
      do {
        let t1 = DispatchTime.now().uptimeNanoseconds
        let dt = MLMultiArrayDataType(rawValue: 0x10010)!
        let inArr = try MLMultiArray(shape: [1, NSNumber(value: height), NSNumber(value: width), 16], dataType: dt)
        let zCpu = Tensor<Float16>(from: z.rawValue.toCPU())
        let dst = inArr.dataPointer.assumingMemoryBound(to: UInt16.self)
        let s1 = inArr.strides[1].intValue, s2 = inArr.strides[2].intValue, s3 = inArr.strides[3].intValue
        zCpu.withUnsafeBytes { raw in
          let src = raw.bindMemory(to: UInt16.self).baseAddress!
          if s3 == 1 && s2 == 16 && s1 == width * 16 {
            memcpy(dst, src, height * width * 16 * 2)
          } else {
            for h in 0..<height { for w in 0..<width { for c in 0..<16 { dst[h * s1 + w * s2 + c * s3] = src[(h * width + w) * 16 + c] } } }
          }
        }
        let prov = try MLDictionaryFeatureProvider(dictionary: ["z": MLFeatureValue(multiArray: inArr)])
        let outProv = try model.prediction(from: prov)
        guard let outArr = outProv.featureValue(for: "out")?.multiArrayValue else { return nil }
        let outH = height * 8, outW = width * 8
        var outCpu = Tensor<Float16>(.CPU, .NHWC(1, outH, outW, outputChannels))
        let src = outArr.dataPointer.assumingMemoryBound(to: UInt16.self)
        let os1 = outArr.strides[1].intValue, os2 = outArr.strides[2].intValue, os3 = outArr.strides[3].intValue
        outCpu.withUnsafeMutableBytes { raw in
          let d = raw.bindMemory(to: UInt16.self).baseAddress!
          if os3 == 1 && os2 == outputChannels && os1 == outW * outputChannels {
            memcpy(d, src, outH * outW * outputChannels * 2)
          } else {
            for h in 0..<outH { for w in 0..<outW { for c in 0..<outputChannels { d[(h * outW + w) * outputChannels + c] = src[h * os1 + w * os2 + c * os3] } } }
          }
        }
        let evalMs = (DispatchTime.now().uptimeNanoseconds - t1) / 1_000_000
        if let d = "VAE-ANE: shape=[1,\(height),\(width),16]->[1,\(outH),\(outW),\(outputChannels)] load_ms=\(loadMs) eval_ms=\(evalMs)\n".data(using: .utf8) {
          FileHandle.standardError.write(d)
        }
        return DynamicGraph.Tensor<FloatType>(from: z.graph.variable(outCpu.toGPU(0)))
      } catch { logErr("\(error)"); return nil }
    }
  }
}

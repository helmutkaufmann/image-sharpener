// swift-tools-version: 6.0
// Copyright (c) 2026, Helmut Kaufmann <software@mercator.li> - BSD-3-Clause, see ../LICENSE
import PackageDescription

let package = Package(
    name: "Sharpener",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "SharpenerCore", targets: ["SharpenerCore"]),
        .executable(name: "sharpener", targets: ["sharpener"]),
        .executable(name: "SharpenerApp", targets: ["SharpenerApp"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.21.0"),
        .package(url: "https://github.com/SDWebImage/libwebp-Xcode", from: "1.5.0"),
    ],
    targets: [
        .target(
            name: "SharpenerCore",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFFT", package: "mlx-swift"),
                .product(name: "libwebp", package: "libwebp-Xcode"),
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(
            name: "sharpener",
            dependencies: ["SharpenerCore"],
            swiftSettings: [.swiftLanguageMode(.v5)]),
        .executableTarget(
            name: "SharpenerApp",
            dependencies: ["SharpenerCore"],
            swiftSettings: [.swiftLanguageMode(.v5)]),
    ])

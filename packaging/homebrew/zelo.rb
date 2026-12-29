class Zelo < Formula
  desc "Zero-dependency Rust systems & Apple Silicon Metal 4 GPU language with Octagon proofs"
  homepage "https://github.com/kiln-sh/Zelo"
  url "https://github.com/kiln-sh/Zelo/archive/refs/tags/v1.2.0.tar.gz"
  # Replace sha256 with the release tarball digest once tag v1.2.0 is published on GitHub:
  # curl -fsSL https://github.com/kiln-sh/Zelo/archive/refs/tags/v1.2.0.tar.gz | shasum -a 256
  license "MIT"
  head "https://github.com/kiln-sh/Zelo.git", branch: "main"

  depends_on "rust" => :build

  def install
    system "cargo", "build", "--release", "--locked", "--bin", "zelo"
    bin.install "target/release/zelo"
    (share/"zelo/runtime").install Dir["runtime/*"]
  end

  test do
    assert_match "zelo 1.2.0", shell_output("#{bin}/zelo --version")
    (testpath/"hello.zl").write <<~EOS
      fn main() -> i64 {
          let x: i64 = 40 + 2
          x
      }
    EOS
    system bin/"zelo", "check", testpath/"hello.zl"
    system bin/"zelo", "fmt", "--check", testpath/"hello.zl"
  end
end

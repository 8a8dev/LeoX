fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:leox-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}

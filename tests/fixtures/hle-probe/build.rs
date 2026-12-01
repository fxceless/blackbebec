fn main() {
    println!("cargo:rustc-link-arg-cdylib=/DELAYLOAD:blackbebe-probe-delayed.dll");
    println!("cargo:rustc-link-lib=delayimp");
}

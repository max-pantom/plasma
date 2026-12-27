# source this: sets up PATH for Blood and the environment workarounds found on this Mac (macOS 27 CLT SDK, wasm-ld).
export PATH="$HOME/.blood/bin:$PATH"
# The Command Line Tools SDK shipped with macOS 27 has a libSystem.tbd that Apple's ld-1267 cannot parse; use the Xcode 26.5 SDK instead.
for sdk in /Applications/Xcode-26.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX26.5.sdk /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk; do
  [ -d "$sdk" ] && { export SDKROOT="${SDKROOT:-$sdk}"; break; }
done
# wasm-ld from Homebrew lld (keg-only layout: the binary is in the Cellar, not in opt/bin).
if [ -z "${BLOOD_WASM_LD:-}" ]; then
  for w in "$(command -v wasm-ld 2>/dev/null)" /opt/homebrew/Cellar/lld/*/bin/wasm-ld; do [ -x "$w" ] && { export BLOOD_WASM_LD="$w"; break; }; done
fi

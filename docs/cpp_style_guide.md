# C++ Style Guide

GiGL enforces C++ style automatically via two tools:

- **clang-format** (`.clang-format`) — code formatting
- **clang-tidy** (`.clang-tidy`) — static analysis and lint

All clang-tidy warnings are treated as errors.

## Running the Tools

```bash
make format_cpp        # Format all C++ files in-place (clang-format)
make check_format_cpp  # Check formatting without modifying (clang-format only, not lint)
make check_lint_cpp    # Run clang-tidy static analysis
```

> **Note — CUDA files (`.cu`) are excluded from clang-tidy.** clang-tidy 15 does not support CUDA syntax and will error
> on `.cu` files. The Makefile defines `CPP_SOURCES_NO_CUDA` (which filters out `.cu` files) and passes only that set to
> clang-tidy. If you add a new `.cu` file, it will not appear in lint output — this is expected. Lint coverage for CUDA
> files requires upgrading to a clang-tidy version with CUDA support.

---

## Build Configuration

All builds use `-O3 -g`: full optimization with debug symbols always enabled. Debug symbols add no runtime overhead and
ensure stack traces are always readable.

---

## Formatting (`.clang-format`)

The style is based on LLVM with the following notable deviations:

### Line length

```
ColumnLimit: 120
```

120 columns rather than the LLVM default of 80. ML and graph code tends to have longer identifiers and nested template
types; 120 gives enough room without forcing awkward wraps.

### Indentation and braces

```
IndentWidth: 4
BreakBeforeBraces: Attach   # K&R / "same-line" style
UseTab: Never
IndentCaseLabels: true      # case labels indented inside switch
NamespaceIndentation: None  # namespace bodies not indented
```

### Pointer and reference alignment

```
PointerAlignment: Left
```

Pointers bind to the type, not the name: `int* x`, not `int *x`.

### Parameter and argument wrapping

```
BinPackArguments: false
BinPackParameters: false
```

When a function call or declaration doesn't fit on one line, every argument/parameter gets its own line. Mixed
"bin-packing" (some on one line, some wrapped) is not allowed.

### Templates

```
AlwaysBreakTemplateDeclarations: true
```

`template <...>` always appears on its own line, keeping the declaration signature visually separate from the template
header.

### Include ordering

Includes are sorted and split into three priority groups (lower number = appears first in the file):

| Priority | Pattern                | Group                                |
| -------- | ---------------------- | ------------------------------------ |
| 1        | `^<(torch\|pybind11)/` | Torch and pybind11 headers (first)   |
| 2        | `^(<\|"gtest/)`        | System and other third-party headers |
| 3        | `.*`                   | Local project headers (last)         |

> When GLT (`graphlearn_torch`) headers are added, include `graphlearn_torch` in the Priority 1 pattern.

### Raw string formatting

Raw string literals with the `pb` delimiter (e.g. `R"pb(...)pb"`) are formatted as TextProto using Google style,
matching the protobuf idiom used throughout the codebase.

---

## Static Analysis (`.clang-tidy`)

### Check philosophy

A broad set of check families is enabled to catch bugs, enforce modern C++ idioms, and maintain readability. All
warnings are errors — there is no "warning-only" category.

Enabled families:

| Family                      | What it covers                                                                                                                         |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| `boost-use-to-string`       | Prefer `std::to_string` over `boost::lexical_cast` for numeric conversions                                                             |
| `bugprone-*`                | Common programming mistakes: dangling handles, suspicious string construction, assert side effects, etc.                               |
| `cert-*`                    | CERT secure coding rules for error handling (`err34-c`), floating-point loops (`flp30-c`), and RNG seeding (`msc32-c`, `msc50/51-cpp`) |
| `clang-diagnostic-*`        | Compiler diagnostic warnings surfaced as lint checks (e.g. `-Wall`, `-Wextra` violations)                                              |
| `cppcoreguidelines-*`       | C++ Core Guidelines: no raw `malloc`, no union member access, no object slicing, safe downcasts                                        |
| `google-*`                  | Google C++ style: explicit constructors, no global names in headers, safe `memset` usage                                               |
| `hicpp-exception-baseclass` | All thrown exceptions must derive from `std::exception`                                                                                |
| `misc-*`                    | Miscellaneous: header-only definitions, suspicious enum usage, throw-by-value/catch-by-reference, etc.                                 |
| `modernize-*`               | Modernize to C++11/14/17: `nullptr`, range-based for, `make_unique`, `using` aliases, etc.                                             |
| `performance-*`             | Unnecessary copies, inefficient string ops, missed `emplace`, type promotions in math functions                                        |
| `readability-*`             | Naming conventions, braces around statements, boolean simplification, function size limits                                             |

### Disabled checks

Some checks in the above families are disabled where they produce excessive noise or conflict with common patterns in
this codebase:

| Disabled check                                        | Reason                                                                                                                                                                                                                                                 |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `bugprone-easily-swappable-parameters`                | Tensor and sampler APIs legitimately have many adjacent same-typed parameters                                                                                                                                                                          |
| `bugprone-implicit-widening-of-multiplication-result` | Crashes clang-tidy 15 on a construct in `ATen/core/dynamic_type.h` (upstream LLVM bug). Re-enable when upgrading past clang-tidy 15.                                                                                                                   |
| `bugprone-narrowing-conversions`                      | Too noisy in ML code mixing `int`/`int64_t`/`size_t` for tensor dimensions                                                                                                                                                                             |
| `misc-confusable-identifiers`                         | Performs an O(n²) comparison of all identifiers in scope to detect Unicode homoglyphs. PyTorch headers introduce thousands of identifiers, making this check account for ~70% of total lint time. All identifiers in this codebase are standard ASCII. |
| `misc-const-correctness`                              | Produces false positives with pybind11 types whose mutation happens through `operator[]` (which is non-const). The check incorrectly suggests `const` on variables that are mutated.                                                                   |
| `misc-no-recursion`                                   | Recursive graph algorithms are intentional                                                                                                                                                                                                             |
| `modernize-avoid-c-arrays`                            | C arrays are needed for pybind11 and C-interop code                                                                                                                                                                                                    |
| `modernize-use-trailing-return-type`                  | Trailing return types (`auto f() -> T`) are only useful when the return type depends on template params. Requiring them everywhere is non-standard and reduces readability.                                                                            |
| `readability-avoid-const-params-in-decls`             | Incorrectly fires on `const T&` parameters in multi-line declarations (clang-tidy 15 bug). The check is meant for top-level const on by-value params, which is a separate, valid concern.                                                              |
| `readability-container-contains`                      | `.contains()` requires C++20; the codebase builds with C++17                                                                                                                                                                                           |
| `readability-identifier-length`                       | Short loop variables (`i`, `j`, `k`) are idiomatic                                                                                                                                                                                                     |
| `readability-function-cognitive-complexity`           | Algorithmic code often requires nesting that is inherent to the problem structure. Enforcing an arbitrary complexity ceiling discourages clarity and encourages artificial decomposition.                                                              |
| `readability-magic-numbers`                           | Literal constants are common in ML code (e.g. feature dimensions)                                                                                                                                                                                      |

### Naming conventions

Enforced via `readability-identifier-naming`:

| Identifier kind                                           | Convention                   | Example           |
| --------------------------------------------------------- | ---------------------------- | ----------------- |
| Classes, enums, unions                                    | `PascalCase`                 | `DistDataset`     |
| Type template parameters                                  | `PascalCase`                 | `NodeType`        |
| Functions, methods                                        | `camelCase`                  | `sampleNeighbors` |
| Variables, parameters, members                            | `camelCase`                  | `numNodes`        |
| Private/protected members                                 | `camelCase` with `_` prefix  | `_nodeFeatures`   |
| Constants (`constexpr`, `const` globals, class constants) | `PascalCase` with `k` prefix | `kMaxBatchSize`   |

> **Note — clang-tidy option names:** `PascalCase` maps to clang-tidy's `CamelCase` enum value; `camelCase` maps to
> `camelBack`.

### Key option tuning

| Option                                                     | Value                  | Effect                                                                                                                                                                                |
| ---------------------------------------------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `WarningsAsErrors`                                         | `*`                    | Every check failure is a hard error in CI                                                                                                                                             |
| `HeaderFilterRegex`                                        | `.*/gigl-core/core/.*` | Scopes checks to our own headers. Using `.*` causes clang-tidy to report warnings from every PyTorch/pybind11 header it parses, flooding output with thousands of third-party issues. |
| `FormatStyle`                                              | `none`                 | clang-tidy does not auto-reformat; use clang-format separately                                                                                                                        |
| `bugprone-string-constructor.LargeLengthThreshold`         | `8388608` (8 MB)       | Strings larger than 8 MB from a length argument are flagged                                                                                                                           |
| `modernize-loop-convert.NamingStyle`                       | `camelBack`            | Auto-generated loop variable names use camelBack, matching `readability-identifier-naming.VariableCase`                                                                               |
| `readability-function-size.LineThreshold`                  | `1000`                 | Functions over 1000 lines are flagged                                                                                                                                                 |
| `readability-braces-around-statements.ShortStatementLines` | `0`                    | Braces required for all control-flow bodies, even single-line                                                                                                                         |

---

## Conventions the Tools Do Not Enforce

Where this document is silent, follow the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html).
Where the two disagree, this document and the tool configs win (e.g. naming is camelCase per the table above, and lines
are 120 columns).

### One `case` label per body in a `switch`

Do not stack several `case` labels on one body. When several values share behavior, use a table of per-value properties
or a small predicate instead. `bugprone-branch-clone` rejects repeated identical branches, so a table is the form that
passes lint.

Handle every enumerator explicitly, so that the compiler reports a new enumerator that no `case` covers. Use `default`
only for values that come from outside the program (e.g. bytes off a socket).

```cpp
// good: one label per body, every enumerator named, no default
switch (kind) {
    case MessageKind::Request:
        return handleRequest(frame);
    case MessageKind::Response:
        return handleResponse(frame);
    case MessageKind::Error:
        return handleError(frame);
}

// bad: stacked labels, and default hides an enumerator that is added later
switch (kind) {
    case MessageKind::Request:
    case MessageKind::Response:
        return handleFrame(frame);
    default:
        return handleError(frame);
}
```

Use a `switch` to dispatch on an enum. With no `default`, the compiler (`-Wall`) warns when a `case` for an enumerator
is missing; an `if`/`else if` chain gets no such warning. The two forms compile to the same code for a few cases, so
speed does not decide.

Use `if` when there are one or two values to test, or when the condition is not one value compared against constants: a
range, a string, or several variables. A `switch` matches integer and enum constants only.

### Comment every field of a struct that defines a binary layout

This covers wire formats, shared-memory records and packed files. Say what each field means and its unit. For padding or
reserved fields, say that they must be zero and that they exist for alignment. Back the layout with
`static_assert(sizeof(...))`.

```cpp
struct Header {
    uint32_t payloadBytes;  // Length of the payload that follows, in bytes.
    uint32_t reserved;      // Must be zero. Pads the header to 8 bytes for alignment.
};
static_assert(sizeof(Header) == 8);
```

### Constants

Constants in headers are `inline constexpr`. A plain namespace-scope `constexpr` has internal linkage, so every
translation unit gets its own copy, which breaks the One Definition Rule when an inline function binds it by reference.
Constants used in one `.cpp` live in that file's unnamed namespace.

A closed set of related values (error codes, message kinds) is an `enum class` with a fixed underlying type, not a list
of integer constants. Bit flags that are combined may stay constants.

```cpp
inline constexpr int64_t kMaxBatchSize = 1024;  // header
enum class MessageKind : uint8_t { Request, Response };
```

### Comments describe the code as it stands

Do not write history in comments ("as before", "unchanged", "not supported yet"). That belongs in the commit message.

### Output parameters come last

A parameter that the function writes through (a non-const reference, or a pointer to a destination buffer) comes after
every input. An in/out parameter, such as a cursor that the function reads and advances, counts as an output. A buffer
and its size or stride stay next to each other, as one parameter.

```cpp
DecodeResult decodeHello(const FrameHeader& header, const uint8_t* payload, size_t size, HelloMessage& out);  // good
void writeHead(uint8_t* frame, uint64_t frameBytes, uint64_t requestId);  // bad: the destination comes first
```

### Return a value or `std::optional` rather than a nullable pointer

When a function may have no result, return `std::optional<T>` for a small value or a view, instead of a pointer that may
be null or a `bool` with an out parameter. C++17 has no `std::optional<T&>`; return a copy of a small struct, or an
optional view, instead. Keep raw pointers for buffers and their views, and keep a null `std::shared_ptr` where shared
ownership is the point.

The same rule covers containers and parameters. When "absent" and "empty" mean different things, wrap the container:
`std::optional<std::vector<T>>`, not a pointer to a vector and not an empty vector that stands for "absent". An optional
input is a `std::optional<T>` parameter (or `const std::optional<T>&` for a large `T`), not a pointer that may be null.

An optional reference to a container that must not be copied is
`std::optional<std::reference_wrapper<const std::vector<T>>>`, because `std::optional<std::vector<T>&>` does not compile
in C++17. Return `std::cref(member)` or `std::nullopt`, and read the vector with `->get()`. The referenced container
must outlive the optional, as with any reference. Prefer `std::optional<std::vector<T>>` when the callee creates the
vector, since the move is free.

```cpp
// good: a view of a member that may not exist, with no copy
std::optional<std::reference_wrapper<const std::vector<int64_t>>> neighborsOf(int64_t nodeId) const {
    auto found = _neighbors.find(nodeId);
    if (found == _neighbors.end()) {
        return std::nullopt;
    }
    return std::cref(found->second);
}

if (auto neighbors = graph.neighborsOf(nodeId)) {
    for (int64_t neighbor : neighbors->get()) { ... }
}

const std::vector<int64_t>* neighborsOf(int64_t nodeId) const;  // bad: null for an unknown node
```

```cpp
std::optional<MessageTypeRules> rulesOf(MessageType type);  // good: empty for an unknown type
const MessageTypeRules* rulesOf(MessageType type);          // bad: null for an unknown type

std::optional<std::vector<Entry>> takeEntries(size_t count);  // good: empty optional means the read failed
const std::vector<Entry>* takeEntries(size_t count);          // bad: null means the read failed
```

### Pass primitives by value

Pass arithmetic types, `bool`, enums, raw pointers and small views (`std::string_view`) by value, not by const
reference. A const reference to a primitive adds an indirection, lets the value alias other memory, and saves no copy.
Use `const T&` for types that are costly to copy (containers, `std::string`, tensors), and for `T` in generic code where
the size is unknown.

```cpp
void setLimit(int64_t maxBytes, bool enforce);                // good
void setLimit(const int64_t& maxBytes, const bool& enforce);  // bad
```

### Take read-only strings as `std::string_view`

A parameter that only reads a string is a `std::string_view`, passed by value. It accepts a `std::string`, a literal and
a part of a larger buffer with no allocation and no copy.

Keep `const std::string&` when the function passes the text to an API that needs a terminating null (`c_str()`), because
a view has none. Take a `std::string` by value when the function keeps the text; do not store a view in a member or
return a view of a local, since a view does not own its characters.

```cpp
bool isKnownTransport(std::string_view name);         // good: reads only
bool isKnownTransport(const std::string& name);       // bad: a literal argument allocates a temporary string
void setName(std::string name) { _name = std::move(name); }  // good: the function keeps the text
```

### Label positional literal arguments

Name literals that are passed by position (`true`, `false`, numbers, `nullptr`, `std::nullopt`, `{}`), and match the
parameter name exactly. `bugprone-argument-comment` checks that the name matches whenever the comment is present; it
does not require the comment, so a missing label is a review finding. A named constant or a variable needs no label.

```cpp
sampler.sample(seeds, /*edgeWeights=*/std::nullopt);  // good
server.start(/*numIoThreads=*/4, /*enableMetrics=*/false);  // good
sampler.sample(seeds, std::nullopt);                  // bad: what is nullopt?
```

---

## pybind11 Extension Modules

Extension modules live under `gigl-core/core/`.

### Naming convention

| File                       | Purpose                                                          |
| -------------------------- | ---------------------------------------------------------------- |
| `python_<name>.cpp`        | pybind11 bindings — contains the `PYBIND11_MODULE` definition    |
| `<name>.cpp` / `<name>.cu` | Implementation — function and class definitions                  |
| `<name>.h`                 | Declarations (function signatures, class definitions, constants) |

Example: to add a `my_op` extension under `gigl-core/core/sampling/`:

```
gigl-core/core/sampling/python_my_op.cpp   ← pybind11 bindings
gigl-core/core/sampling/my_op.cpp          ← implementation
```

The compiled `.so` is installed into the `gigl_core` package and importable as `gigl_core.<name>`.

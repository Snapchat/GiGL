// Keeps the dependencies between the directories of core/ one-way: distributed/ may use networking/, sampling/ and
// features/, which know nothing of it or of each other.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>

namespace {

// The directories that may include neither each other nor distributed/.
constexpr std::array<std::string_view, 3> kLowerLayers{"networking", "sampling", "features"};

// The path an #include line names, or empty if the line is not one.
std::optional<std::string_view> includedPath(std::string_view line) {
    const auto skipSpaces = [&line] { line.remove_prefix(std::min(line.find_first_not_of(" \t"), line.size())); };
    skipSpaces();
    if (!line.starts_with('#')) {
        return std::nullopt;
    }
    line.remove_prefix(1);
    skipSpaces();
    if (!line.starts_with("include")) {
        return std::nullopt;
    }
    const size_t open = line.find_first_of("\"<");
    if (open == std::string_view::npos) {
        return std::nullopt;
    }
    line.remove_prefix(open + 1);
    return line.substr(0, line.find_first_of("\">"));
}

// Whether `line`, in the file at `path` (relative to core/), is an include that the layering forbids.
bool isForbiddenInclude(const std::filesystem::path& path, std::string_view line) {
    std::optional<std::string_view> included = includedPath(line);
    if (!included) {
        return false;
    }
    while (included->starts_with("../")) {
        included->remove_prefix(3);
    }
    const std::string directory = path.begin()->string();
    const std::string_view target = included->substr(0, included->find('/'));
    const std::string fileName = path.filename().string();
    const bool isBinding = fileName.starts_with("python_") && path.extension() == ".cpp";
    const bool isLowerLayer = std::find(kLowerLayers.begin(), kLowerLayers.end(), directory) != kLowerLayers.end();

    if (target == "pybind11") {
        return !isBinding || directory == "networking";
    }
    if (target == "torch") {
        return directory == "networking";
    }
    if (target == "distributed") {
        return isLowerLayer || (directory != "distributed" && !isBinding);
    }
    const bool targetIsLowerLayer = std::find(kLowerLayers.begin(), kLowerLayers.end(), target) != kLowerLayers.end();
    return isLowerLayer && targetIsLowerLayer && target != directory;
}

TEST(LayeringTest, NoSourceFileHasAForbiddenInclude) {
    const std::filesystem::path core(GIGL_CORE_SOURCE_DIR);
    size_t networkingFiles = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(core)) {
        if (!entry.is_regular_file() || entry.path().extension() == ".md") {
            continue;
        }
        const std::filesystem::path path = entry.path().lexically_relative(core);
        if (*path.begin() == "networking") {
            ++networkingFiles;
        }
        std::ifstream file(entry.path());
        ASSERT_TRUE(file) << path;
        for (std::string line; std::getline(file, line);) {
            EXPECT_FALSE(isForbiddenInclude(path, line)) << path << ": " << line;
        }
    }
    EXPECT_GT(networkingFiles, 0U) << core;
}

TEST(LayeringTest, TheCheckFlagsForbiddenIncludesOnly) {
    EXPECT_TRUE(isForbiddenInclude("networking/a.h", "#include \"distributed/b.h\""));
    EXPECT_TRUE(isForbiddenInclude("networking/a.h", "  #  include \"sampling/b.h\""));
    EXPECT_TRUE(isForbiddenInclude("sampling/a.cpp", "#include \"../features/b.h\""));
    EXPECT_TRUE(isForbiddenInclude("networking/a.cpp", "#include <torch/torch.h>"));
    EXPECT_TRUE(isForbiddenInclude("networking/python_a.cpp", "#include <pybind11/pybind11.h>"));
    EXPECT_TRUE(isForbiddenInclude("distributed/a.cpp", "#include <pybind11/pybind11.h>"));
    EXPECT_TRUE(isForbiddenInclude("common/a.cpp", "#include \"distributed/b.h\""));

    EXPECT_FALSE(isForbiddenInclude("networking/a.cpp", "#include \"networking/b.h\""));
    EXPECT_FALSE(isForbiddenInclude("sampling/a.cpp", "#include <torch/torch.h>"));
    EXPECT_FALSE(isForbiddenInclude("distributed/a.cpp", "#include \"features/b.h\""));
    EXPECT_FALSE(isForbiddenInclude("distributed/python_a.cpp", "#include <pybind11/pybind11.h>"));
    EXPECT_FALSE(isForbiddenInclude("common/python_a.cpp", "#include \"distributed/b.h\""));
    EXPECT_FALSE(isForbiddenInclude("networking/a.h", "// See distributed/b.h."));
}

} // namespace

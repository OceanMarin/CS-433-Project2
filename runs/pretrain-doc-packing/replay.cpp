// W24's length-only W2 replay, instrumented for document boundaries and crops.
#include <array>
#include <cstdint>
#include <deque>
#include <iostream>
#include <map>
#include <vector>

struct Batch {
    int file, group;
    std::vector<int> lengths;
};

struct Stream {
    std::vector<Batch> batches;
    std::size_t next = 0;
    int epoch = 1, file = 0, group = 0;
    std::int64_t fetched = 0, targets = 0, repeated_targets = 0;
    std::int64_t used_docs = 0, cropped_docs = 0, cropped_oversize = 0;
    std::int64_t popped_tokens = 0, cropped_doc_tokens = 0, discarded = 0;
    std::int64_t cropped_targets = 0, oversized_targets = 0;
    std::int64_t causal_pairs = 0, cross_pairs = 0;
};

struct Document {
    int source, epoch;
};

int main() {
    std::array<Stream, 3> streams;
    const std::array<double, 3> weights{0.2, 0.4, 0.4};
    int source, file, group, count;
    std::map<int, std::int64_t> code_lengths;
    while (std::cin >> source >> file >> group >> count) {
        Batch batch{file, group, std::vector<int>(count)};
        for (int &length : batch.lengths) {
            if (!(std::cin >> length) || length < 1) return 2;
            if (source == 2) ++code_lengths[length];
        }
        streams.at(source).batches.push_back(std::move(batch));
    }
    for (auto [length, count] : code_lengths) {
        std::cout << "length " << length << ' ' << count << '\n';
    }
    for (const auto &stream : streams) if (stream.batches.empty()) return 1;
    std::map<int, std::deque<Document>> buffer;
    int buffered = 0;
    std::int64_t fetched = 0;
    constexpr int rows_per_update = 128;
    constexpr int steps = 4737;
    std::int64_t cross_pairs = 0, multi_doc_rows = 0, boundary_targets = 0;
    for (int row = 0; row < steps * rows_per_update + 32; ++row) {
        int remaining = 1025;
        int document_segments = 0;
        while (remaining > 0) {
            while (buffered < 1000) {
                int selected = 0;
                double deficit = weights[0] * (fetched + 1) - streams[0].fetched;
                for (int i = 1; i < 3; ++i) {
                    double candidate = weights[i] * (fetched + 1) - streams[i].fetched;
                    if (candidate > deficit) {
                        deficit = candidate;
                        selected = i;
                    }
                }
                auto &stream = streams[selected];
                if (stream.next == stream.batches.size()) {
                    stream.next = 0;
                    ++stream.epoch;
                }
                const auto &batch = stream.batches[stream.next++];
                stream.file = batch.file;
                stream.group = batch.group;
                for (int length : batch.lengths) {
                    buffer[length].push_back({selected, stream.epoch});
                    stream.fetched += length;
                    fetched += length;
                    ++buffered;
                }
            }
            auto fit = buffer.upper_bound(remaining);
            if (fit != buffer.begin()) --fit;
            const auto doc = fit->second.front();
            const int used = std::min(fit->first, remaining);
            const int targets = used - (remaining == 1025);
            auto &stream = streams[doc.source];
            stream.targets += targets;
            if (doc.epoch > 1) stream.repeated_targets += targets;
            ++stream.used_docs;
            stream.popped_tokens += fit->first;
            if (fit->first > used) {
                ++stream.cropped_docs;
                stream.cropped_doc_tokens += fit->first;
                stream.discarded += fit->first - used;
                stream.cropped_targets += targets;
                if (fit->first > 1025) {
                    ++stream.cropped_oversize;
                    stream.oversized_targets += targets;
                }
            }
            const int start = 1025 - remaining;
            const int inputs = std::min(used, 1024 - start);
            const auto crossed = static_cast<std::int64_t>(start) * inputs;
            cross_pairs += crossed;
            stream.cross_pairs += crossed;
            stream.causal_pairs += crossed + static_cast<std::int64_t>(inputs) * (inputs + 1) / 2;
            document_segments += inputs > 0;
            boundary_targets += start > 0;
            remaining -= used;
            fit->second.pop_front();
            if (fit->second.empty()) buffer.erase(fit);
            --buffered;
        }
        multi_doc_rows += document_segments > 1;
        const int rows = row + 1;
        const bool update = rows % rows_per_update == 0;
        const int step = rows / rows_per_update;
        const bool checkpoint = rows % rows_per_update == 32 &&
            ((step > 0 && step % 1000 == 0) || step == steps);
        if (checkpoint || (update && step == steps)) {
            for (const auto &stream : streams) {
                std::cout << "source " << rows << ' ' << stream.fetched << ' ' << stream.targets << ' '
                          << stream.repeated_targets << ' ' << stream.epoch << ' '
                          << stream.file << ' ' << stream.group << ' ' << stream.used_docs << ' '
                          << stream.cropped_docs << ' ' << stream.cropped_oversize << ' '
                          << stream.popped_tokens << ' ' << stream.cropped_doc_tokens << ' '
                          << stream.discarded << ' ' << stream.cropped_targets << ' '
                          << stream.oversized_targets << ' ' << stream.causal_pairs << ' '
                          << stream.cross_pairs << '\n';
            }
            std::cout << "attention " << rows << ' ' << cross_pairs << ' ' << multi_doc_rows
                      << ' ' << boundary_targets << '\n';
        }
    }
}

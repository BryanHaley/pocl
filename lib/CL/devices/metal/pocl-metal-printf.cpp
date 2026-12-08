// Copyright 2022 The clvk authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Modified by The MooGL Project: clvk's printf buffer decoder (src/printf.cpp)
// reading the Metal driver's printf descriptors and printing to stdout.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#include "pocl-metal-compile.h"

namespace {

char get_fmt_conversion(const std::string &fmt) {
    auto conversionSpecPos = fmt.find_first_of("diouxXfFeEgGaAcsp");
    return fmt.at(conversionSpecPos);
}

template <typename T> T read_buff(const char *data) {
    T out;
    memcpy(&out, data, sizeof(T));
    return out;
}

const metal_printf_t *find_printf(const metal_program_t *p, uint32_t id) {
    for (uint32_t i = 0; i < p->nprintfs; i++)
        if (p->printfs[i].id == id)
            return &p->printfs[i];
    return nullptr;
}

std::string get_vector_fmt(std::string fmt, int &vector_size, int &element_size,
                           std::string &remaining_fmt) {
    // Consume flags (skipping initial '%')
    auto pos = fmt.find_first_not_of(" +-#0", 1ul);
    // Consume precision and field width
    pos = fmt.find_first_not_of("123456789.", pos);

    if (pos == std::string::npos || fmt.at(pos) != 'v') {
        vector_size = 1;
        return fmt;
    }

    // Trim the data after the conversion specifier and store it in
    // `remaining_fmt`
    auto pos_conversion = fmt.find_first_of("diouxXfFeEgGaAcsp");
    auto fmt_specifier = fmt.substr(0, pos_conversion + 1);
    remaining_fmt = fmt.substr(pos_conversion + 1);
    fmt = fmt_specifier;

    size_t vec_length_pos_start = ++pos;
    // Assume vec len is at max 8 in which case we need just one digit.
    size_t vec_length_pos_end = pos + 1;
    // Check if len is 16 and update accordingly.
    if (fmt[vec_length_pos_start] == '1') {
        vec_length_pos_end++;
    }
    auto vec_length_str = fmt.substr(vec_length_pos_start,
                                     vec_length_pos_end - vec_length_pos_start);
    int vec_length = std::atoi(vec_length_str.c_str());

    auto fmt_pre_vec_len = fmt.substr(0, vec_length_pos_start - 1);
    auto fmt_post_vec_len = fmt.substr(vec_length_pos_end, fmt.size());
    fmt = fmt_pre_vec_len + fmt_post_vec_len;

    // The length modifier is required with vectors
    if (fmt_post_vec_len.find("hh") != std::string::npos) {
        element_size = 1;
    } else if (fmt_post_vec_len.find("hl") != std::string::npos) {
        element_size = 4;
    } else if (fmt_post_vec_len.find("h") != std::string::npos) {
        element_size = 2;
    } else if (fmt_post_vec_len.find("l") != std::string::npos) {
        element_size = 8;
    }

    // snprintf doesn't understand 'hl'
    size_t hl = fmt.find("hl");
    if (hl != std::string::npos) {
        fmt.erase(hl, 2);
    }

    vector_size = vec_length;
    return fmt;
}

std::string print_part(const std::string &fmt, const char *data, size_t size) {
    size_t out_size = fmt.size() + 1024;
    std::vector<char> out(out_size);
    out[0] = '\0';

    auto conversion = std::tolower(get_fmt_conversion(fmt));
    bool finished = false;
    while (!finished) {
        int written = 0;
        switch (conversion) {
        case 's': {
            written = snprintf(out.data(), out_size, fmt.c_str(), data);
            break;
        }
        case 'f':
        case 'e':
        case 'g':
        case 'a': {
            if (size == 2)
                written = snprintf(out.data(), out_size, fmt.c_str(),
                                   (double)read_buff<__fp16>(data));
            else if (size == 4)
                written = snprintf(out.data(), out_size, fmt.c_str(),
                                   read_buff<float>(data));
            else
                written = snprintf(out.data(), out_size, fmt.c_str(),
                                   read_buff<double>(data));
            break;
        }
        default: {
            if (size == 1)
                written = snprintf(out.data(), out_size, fmt.c_str(),
                                   read_buff<uint8_t>(data));
            else if (size == 2)
                written = snprintf(out.data(), out_size, fmt.c_str(),
                                   read_buff<uint16_t>(data));
            else if (size == 4)
                written = snprintf(out.data(), out_size, fmt.c_str(),
                                   read_buff<uint32_t>(data));
            else
                written = snprintf(out.data(), out_size, fmt.c_str(),
                                   read_buff<uint64_t>(data));
            break;
        }
        }

        if (written < 0) {
            out[0] = '\0';
            finished = true;
        } else if (written < static_cast<long>(out_size)) {
            finished = true;
        } else {
            out_size *= 2;
            out.resize(out_size);
        }
    }

    return std::string(out.data());
}

void process_printf(const metal_program_t *p, const char *&data,
                    const char *data_end) {
    uint32_t printf_id = read_buff<uint32_t>(data);
    data += 4;
    const metal_printf_t *desc = find_printf(p, printf_id);
    if (!desc) {
        data = data_end;
        return;
    }
    std::string format_string = desc->format;

    std::stringstream printf_out{};

    size_t next_part = format_string.find_first_of('%');
    if (next_part == std::string::npos) {
        next_part = format_string.size();
        data = data_end;
    }
    printf_out << format_string.substr(0, next_part);

    size_t arg_idx = 0;
    while (next_part < format_string.size()) {
        size_t part_start = next_part;
        size_t part_end = format_string.find_first_of('%', part_start + 1);
        auto part_fmt = format_string.substr(part_start, part_end - part_start);

        if (part_end == part_start + 1) {
            printf_out << "%";
            next_part = part_start = part_end + 1;
            part_end = format_string.find_first_of('%', part_start);
            if (part_end != std::string::npos && part_end > part_start) {
                part_fmt =
                    format_string.substr(part_start, part_end - part_start);
                printf_out << part_fmt;
                next_part = part_end;
            }
            continue;
        } else if (part_end == std::string::npos && arg_idx >= desc->nsizes) {
            printf_out << part_fmt;
            break;
        }
        if (arg_idx >= desc->nsizes) {
            data = data_end;
            break;
        }

        size_t size = desc->sizes[arg_idx];

        if (data + size > data_end) {
            data += size;
            return;
        }

        int vec_len = 0;
        int el_size = 0;
        std::string remaining_str;
        part_fmt = get_vector_fmt(part_fmt, vec_len, el_size, remaining_str);

        if (vec_len < 2) {
            if (get_fmt_conversion(part_fmt) == 's') {
                const metal_printf_t *str =
                    find_printf(p, read_buff<uint32_t>(data));
                printf_out << print_part(part_fmt, str ? str->format : "",
                                         size);
            } else {
                printf_out << print_part(part_fmt, data, size);
            }
            data += size;
        } else {
            if (el_size == 0) {
                el_size = size / vec_len;
            }
            auto *data_start = data;
            for (int i = 0; i < vec_len - 1; i++) {
                printf_out << print_part(part_fmt, data, el_size) << ",";
                data += el_size;
            }
            printf_out << print_part(part_fmt, data, el_size) << remaining_str;
            data = data_start + size;
        }

        next_part = part_end;
        arg_idx++;
    }

    fputs(printf_out.str().c_str(), stdout);
}

} // namespace

// The buffer starts with the number of 32-bit words the kernels wrote.
extern "C" void metal_print_buffer(const metal_program_t *p, const void *buffer,
                                   size_t size) {
    const char *data = static_cast<const char *>(buffer);
    size_t written = read_buff<uint32_t>(data) * 4ul;
    data += 4;
    const char *data_end = data + std::min(written, size - 4);

    while (data < data_end)
        process_printf(p, data, data_end);
    fflush(stdout);
}

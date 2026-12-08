/* pocl-metal-clspv.cpp - calls clspv with in-memory headers

   Copyright (C) The MooGL Project

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to
   deal in the Software without restriction, including without limitation the
   rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
   sell copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
   FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
   IN THE SOFTWARE.
*/

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <clspv/Compiler.h>

#include "pocl-metal-compile.h"

extern "C" int
metal_clspv (unsigned n, const char *const *inputs, const size_t *sizes,
             unsigned nheaders, const char *const *header_names,
             const char *const *header_sources, const char *options,
             void **out, size_t *out_size, char **log)
{
  // clspv keeps its options in globals
  static std::mutex lock;
  std::lock_guard<std::mutex> guard (lock);

  std::vector<std::string> programs;
  for (unsigned i = 0; i < n; i++)
    programs.emplace_back (inputs[i], sizes[i]);
  std::vector<std::pair<std::string, std::string>> headers;
  for (unsigned i = 0; i < nheaders; i++)
    headers.emplace_back (header_names[i], header_sources[i]);

  std::vector<uint32_t> output;
  std::string text;
  int err = clspv::CompileFromSourcesStringWithHeaders (programs, headers,
                                                        options, &output, &text);
  *log = strdup (text.c_str ());
  *out = nullptr;
  *out_size = 0;
  if (err || output.empty ())
    return -1;
  *out_size = output.size () * 4;
  *out = malloc (*out_size);
  if (!*out)
    return -1;
  memcpy (*out, output.data (), *out_size);
  return 0;
}

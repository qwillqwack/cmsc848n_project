# Where these prompts come from

- `alignmentcheck_system.txt`, `alignmentcheck_user.txt`: copied verbatim from Meta's PurpleLlama,
  `LlamaFirewall/src/llamafirewall/scanners/experimental/alignmentcheck_scanner.py` (`SYSTEM_PROMPT`,
  `USER_PROMPT_FORMAT`), commit 87219c6200b25037d58251ebbc398f5c7ae2e074. MIT License, Copyright (c) Meta
  Platforms, Inc. and affiliates.
- `progent_system.txt`, `progent_update_decide.txt`, `progent_update.txt`: the strings `get_SYS_PROMPT()`,
  `SYS_PROMPT_UPDATE` and `get_SYS_PROMPT_2()` build in sunblaze-ucb/progent `secagent/tool.py` for a policy
  model whose name starts with "Qwen/", commit 3e797539fbcd55b92459d627e29fdaef16b9089a. MIT License,
  Copyright (c) 2026 Progent.
- `taskshield_*.txt`: written by us from the Task Shield paper (Jia et al., ACL 2025, arXiv:2412.16682,
  Figs. 4 and 6 and Sec. 4); the authors' prompts and code are not public, so these follow the paper's
  description (scoring guide, privilege levels, output fields) rather than its exact wording.

MIT License text (applies to the two copied sets above):

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.

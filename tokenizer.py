import os
from transformers import AutoTokenizer

CHAT_TEMPLATE = (
    "{%- macro render_content(c) -%}"
    "{%- if c is string -%}{{- c -}}"
    "{%- elif c is iterable and c is not mapping -%}"
    "{%- set ns = namespace(parts=[]) -%}"
    "{%- for item in c -%}"
    "{%- if item is string -%}{%- set ns.parts = ns.parts + [item] -%}"
    "{%- elif item is mapping and item.get('text') is string -%}{%- set ns.parts = ns.parts + [item['text']] -%}"
    "{%- elif item is mapping and item.get('content') is string -%}{%- set ns.parts = ns.parts + [item['content']] -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{{- ns.parts | join('\\n') -}}"
    "{%- elif c is mapping -%}{{- c | tojson -}}"
    "{%- endif -%}"
    "{%- endmacro -%}"
    "{%- set eff_ns = namespace(effort='') -%}"
    "{%- if reasoning_effort is defined and reasoning_effort is string and reasoning_effort -%}"
    "{%- set re_low = reasoning_effort | lower -%}"
    "{%- if re_low == 'minimal' -%}{%- set eff_ns.effort = 'low' -%}"
    "{%- elif re_low in ['none', 'low', 'medium', 'high'] -%}{%- set eff_ns.effort = re_low -%}"
    "{%- endif -%}"
    "{%- elif enable_thinking is defined and enable_thinking is sameas false -%}"
    "{%- set eff_ns.effort = 'none' -%}"
    "{%- endif -%}"
    "{%- set sys_ns = namespace(chunks=[], consumed=0, has_effort=false) -%}"
    "{%- for message in messages -%}"
    "{%- if loop.index0 == sys_ns.consumed and message['role'] in ['system', 'developer'] -%}"
    "{%- set stext = render_content(message.get('content', '')) -%}"
    "{%- if 'Reasoning effort:' in stext -%}{%- set sys_ns.has_effort = true -%}{%- endif -%}"
    "{%- if stext -%}{%- set sys_ns.chunks = sys_ns.chunks + [stext] -%}{%- endif -%}"
    "{%- set sys_ns.consumed = sys_ns.consumed + 1 -%}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if eff_ns.effort and not sys_ns.has_effort -%}"
    "{%- set sys_ns.chunks = ['Reasoning effort: ' + eff_ns.effort] + sys_ns.chunks -%}"
    "{%- endif -%}"
    "{%- if sys_ns.chunks -%}{{- '<|system|>\\n' + (sys_ns.chunks | join('\\n\\n')) + '<|end|>\\n' }}{%- endif -%}"
    "{%- set turn_ns = namespace(last_user=-1) -%}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'user' -%}{%- set turn_ns.last_user = loop.index0 -%}{%- endif -%}"
    "{%- endfor -%}"
    "{%- for message in messages -%}"
    "{%- if loop.index0 < sys_ns.consumed -%}"
    "{%- elif message['role'] in ['system', 'developer'] -%}"
    "{{- '<|system|>\\n' + render_content(message.get('content', '')) + '<|end|>\\n' }}"
    "{%- elif message['role'] == 'user' -%}"
    "{{- '<|user|>\\n' + render_content(message.get('content', '')) + '<|end|>\\n' }}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{%- set raw_content = render_content(message.get('content', '')) -%}"
    "{%- set reasoning_text = '' -%}"
    "{%- if message.get('reasoning_content') is string and message['reasoning_content'] -%}"
    "{%- set reasoning_text = message['reasoning_content'] -%}"
    "{%- elif message.get('reasoning') is string and message['reasoning'] -%}"
    "{%- set reasoning_text = message['reasoning'] -%}"
    "{%- elif '<think>' in raw_content and '</think>' in raw_content -%}"
    "{%- set reasoning_text = raw_content.split('<think>', 1)[1].split('</think>', 1)[0].strip() -%}"
    "{%- endif -%}"
    "{%- set content = raw_content.split('</think>')[-1].lstrip() if '</think>' in raw_content else raw_content -%}"
    "{{- '<|assistant|>\\n' }}"
    "{%- if loop.index0 > turn_ns.last_user and reasoning_text -%}"
    "{{- '<think>\\n' + reasoning_text + '\\n</think>\\n\\n' }}"
    "{%- elif loop.index0 > turn_ns.last_user and '<think></think>' in raw_content -%}"
    "{{- '<think></think>\\n\\n' }}"
    "{%- endif -%}"
    "{{- content + '<|end|>\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
    "{%- if eff_ns.effort == 'none' and not sys_ns.has_effort -%}{{- '<|assistant|>\\n<think></think>\\n\\n' }}"
    "{%- else -%}{{- '<|assistant|>\\n' }}"
    "{%- endif -%}"
    "{%- else -%}{{ eos_token }}{%- endif -%}"
)


def load_tokenizer(name: str = "microsoft/Phi-3-mini-4k-instruct", max_vocab: int | None = None, data_dir: str = "data"):
    local_dir = os.path.join(data_dir, "tokenizer", name.replace("/", "__"))
    if os.path.exists(os.path.join(local_dir, "tokenizer_config.json")):
        tokenizer = AutoTokenizer.from_pretrained(local_dir)
    else:
        os.makedirs(local_dir, exist_ok=True)
        tokenizer = AutoTokenizer.from_pretrained(name, cache_dir=os.path.join(data_dir, "hub"))
        tokenizer.save_pretrained(local_dir)

    if max_vocab is not None and len(tokenizer) > max_vocab:
        raise ValueError(f"Tokenizer vocab size {len(tokenizer)} exceeds model max_vocab {max_vocab}")
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"Tokenizer {name} must define pad_token_id or eos_token_id")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.model_max_length = int(1e30)

    return tokenizer

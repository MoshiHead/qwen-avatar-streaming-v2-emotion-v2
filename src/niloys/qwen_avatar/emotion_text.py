"""Emotion predictor, text side (torch-free): labels, Aiden's clause segmentation, model inputs,
code-spoken phrases and the runtime decision policy.

Why text (and not audio)
    In the Qwen pipeline every clause exists as TEXT before its audio: the thinker (Qwen3.5-4B,
    greedy) streams sentences, live_session cuts them into clauses (PublicSpeech + split_lead)
    and only then Qwen3-TTS (CustomVoice, one fixed speaker, no per-turn style instruction)
    synthesises them. TTS prosody is a function of that same text, so the audio carries no
    emotion the text does not already determine, and it arrives 0.2-1 s later. Predicting from
    the text (+ the conversation) costs zero added latency: the prediction runs while TTS
    synthesises the clause.

What the label means
    The emotion AIDEN intends with the reply, never a copy of the user's mood (since 2026-12-26):
      1. Aiden's words are clearly emotional ("It's heartbreaking", "You can do this!") -> that emotion;
      2. the reply is polite but vague ("I'm sorry to hear that") -> the user's message tells what Aiden reacts to:
         a death = sad, a stolen deposit = angry on the user's behalf, a rat in the soup = disgust;
      3. the user is angry at or rude to Aiden and Aiden stays calm -> neutral, never angry back;
      4. only calm, practical help or facts -> neutral, also on an upsetting topic.
    A reply may change its mood halfway: the newest sentence with a feeling decides ("I am not mad at all. I am so sorry about
    your cat." = neutral, then sad); a tip or a question after sympathy does not end the sympathy.

Everything here must stay identical between dataset generation, training and the service, so
it lives in one module without torch / transformers imports.
"""
from __future__ import annotations

import hashlib
import re

LABELS = ("neutral", "happy", "sad", "angry", "surprise", "disgust")   # == emotion.EMOTION_NAMES 0..5
LABEL_INDEX = {n: i for i, n in enumerate(LABELS)}
NUM_LABELS = len(LABELS)
ALIASES = {"joy": "happy", "happiness": "happy", "sadness": "sad", "anger": "angry", "surprised": "surprise",
           "disgusted": "disgust", "neutrality": "neutral", "calm": "neutral"}

DEFINITIONS = {
    "neutral": "calm and attentive: Aiden gives facts, practical help or a plain answer without any word of feeling, also on "
               "an upsetting topic; or Aiden stays calm or briefly apologises when the user is rude to Aiden",
    "happy": "glad: Aiden is cheerful, amused, thankful or encouraging, or politely welcomes the user's good news, success, "
             "celebration or love",
    "sad": "sorrowful or sympathetic: Aiden is sad about something, or politely sympathises with a death, illness, "
           "separation, loneliness, failure or loss where nobody did wrong on purpose",
    "angry": "indignant about a third party, never about the user: Aiden is outraged, or politely sympathises when "
             "someone cheated, robbed, insulted or mistreated the user or others",
    "surprise": "astonished: Aiden can hardly believe something, or politely reacts to very unlikely news from the user "
                "(winning the lottery, a deer in the living room)",
    "disgust": "grossed out: Aiden finds something revolting, or politely sympathises about spoiled food, vermin, filth, "
               "bad smells or bodily grossness",
}

# ------------------------------------------------------------------ Aiden's clause segmentation
# Copied from integration/qwen_duplex/live_session.py (PublicSpeech, lead_cut, split_lead) so the
# training prefixes are exactly the clause boundaries the avatar service sees at runtime.
# tests: qwen_avatar.test_emotion_text (parity with live_session when it is importable).

LEAD_WORDS = 6
FUNCTION_WORDS = frozenset(
    'a an the of to in on at by for from with and or but so as than that which who whose '
    'is are was were be been being am it its this these those there their his her my your '
    'our not no into onto about over under after before during if when while because '
    'very more most much quite really just also too such'.split())


def lead_cut(text, max_words):
    words = list(re.finditer(r'\S+(?=\s)', text))
    for m in words[:max_words]:
        if re.search(r'[A-Za-z][,;:.!?]["”’)]*$', m.group()):
            return m.end()
    if len(words) < max_words:
        return 0
    for j in range(max_words - 1, min(max_words + 3, len(words))):
        word = words[j].group().lower().strip('"“”‘’()')
        if word not in FUNCTION_WORDS and not word.endswith('ly'):
            return words[j].end()
    return words[max_words - 1].end() if len(words) >= max_words + 3 else 0


def split_lead(text, max_words=8):
    words = text.split()
    if len(words) <= max_words:
        return text, ''
    cut = text.find(',')
    if 0 < cut < len(text) - 1 and len(text[:cut].split()) <= max_words:
        return text[:cut + 1].strip(), text[cut + 1:].strip()
    return ' '.join(words[:max_words]), ' '.join(words[max_words:])


class PublicSpeech:
    def __init__(self, lead_words=0):
        self.offset = 0
        self.lead_words = lead_words

    @staticmethod
    def public(raw):
        raw = re.sub(r'^\s*<think>.*?</think>\s*', '', raw, flags=re.S)
        return raw.split('<', 1)[0]

    def feed(self, raw, final=False):
        text = self.public(raw)
        out = []
        while rest := text[self.offset:]:
            boundary = re.search(r'[.!?](?=\s)|[,;](?=\s)', rest)
            end = boundary.end() if boundary and boundary.end() >= 18 else 0
            if not end:
                phrase = re.search(r'[.!?](?=\s)', rest[18:])
                end = 18 + phrase.end() if phrase else 0
            if not end and len(rest) > 75:
                end = rest.rfind(' ', 24, 76)
            if self.offset == 0 and self.lead_words and not final:
                lead = lead_cut(rest, self.lead_words)
                if lead and (end <= 0 or lead < end):
                    end = lead
            if end <= 0 and (final or text != raw and '<tool_call>' in raw):
                end = len(rest)
            if end <= 0:
                break
            if rest[:end].strip():
                out.append(rest[:end].strip())
            self.offset += end
        return out


def speech_clauses(response: str, lead_words: int = LEAD_WORDS) -> list[str]:
    """The clauses the avatar receives for this reply text (thinker streaming simulated word by
    word, then live_session.generate's split_lead of the first model sentence)."""
    text = re.sub(r'\s+', ' ', str(response or '')).strip()
    if not text:
        return []
    sp = PublicSpeech(lead_words=lead_words)
    sentences = []
    for m in re.finditer(r'\S+', text):
        sentences += sp.feed(text[:m.end()])
    sentences += sp.feed(text, final=True)
    out = []
    for i, s in enumerate(sentences):
        if i == 0:                      # avatar mode: generate() always splits the first sentence
            head, tail = split_lead(s, lead_words + 3 if lead_words else 8)
            if tail:
                out += [head, tail]
                continue
        out.append(s)
    return out


def clause_prefixes(response: str, lead_words: int = LEAD_WORDS) -> list[str]:
    """Cumulative reply text after each clause: what the predictor sees at each decision point."""
    cl = speech_clauses(response, lead_words)
    return [' '.join(cl[:i + 1]) for i in range(len(cl))]


# ------------------------------------------------------------------ code-spoken phrases
# Spoken by live_session itself (not the model): never evidence of the reply's emotion.
CODE_PHRASES = frozenset(p.replace('’', "'") for p in (
    'I’ll check the web.',
    'I couldn’t verify that with web search right now.',
    'This is a demo forecast, not live weather.',
    'The search didn’t turn up a clear answer for that. Could you tell me a bit more?',
    'The search didn’t turn up a clear answer for that. Could you tell me a bit more about what you want to know?',
    'I couldn’t complete that lookup. Could you rephrase the request?',
))


def is_code_phrase(text: str) -> bool:
    t = re.sub(r'\s+', ' ', str(text or '')).strip().replace('’', "'")
    return t in CODE_PHRASES or t.startswith("Here's what I found:")


# ------------------------------------------------------------------ model inputs

def _clip_tail(s: str, n: int) -> str:
    s = re.sub(r'\s+', ' ', str(s or '')).strip()
    return s if len(s) <= n else '…' + s[-n:].split(' ', 1)[-1]


MAX_RESPONSE_CHARS, MAX_USER_CHARS = 420, 300


def model_inputs(response: str, user: str = '', prev: str = '') -> tuple[str, str]:
    """(segment A, segment B) of the classifier: A = Aiden's reply so far (what is being
    classified), B = the user's latest message.
    `prev` (Aiden's previous reply) is accepted but NOT used (since 2026-12-26). Live, a cheerful earlier reply turned the
    consoling of a dead cat into a happy face, and that sadness then coloured the next replies. Without it an old mood cannot
    leak into a new reply, by construction."""
    a = _clip_tail(response, MAX_RESPONSE_CHARS) or '…'            # long reply: keep the NEWEST words, they decide the face
    return a, ('User: ' + _clip_tail(user, MAX_USER_CHARS) if user and str(user).strip() else 'User: …')


def asr_style(text: str, rnd) -> str:
    """Whisper-like variation of a user message (training augmentation): lower case, missing
    final punctuation, a leading filler."""
    t = str(text or '')
    r = rnd.random()
    if r < 0.25:
        t = t.lower()
    if rnd.random() < 0.25:
        t = re.sub(r'[.!?]+\s*$', '', t)
    if rnd.random() < 0.10:
        t = rnd.choice(['Um, ', 'So, ', 'Uh, ', 'Okay, ', 'Hey, ']) + (t[:1].lower() + t[1:] if t else t)
    return t


def stable_hash(s: str) -> int:
    return int(hashlib.sha1(s.encode('utf-8')).hexdigest()[:12], 16)


def label_name(x) -> str:
    """'happy' | 'Joy' | 1 -> 'happy'; ValueError if unknown."""
    if isinstance(x, int) or (isinstance(x, str) and x.strip().isdigit()):
        i = int(x)
        if 0 <= i < NUM_LABELS:
            return LABELS[i]
        raise ValueError(f'label index {i} out of range')
    s = str(x).strip().lower()
    s = ALIASES.get(s, s)
    if s not in LABEL_INDEX:
        raise ValueError(f'unknown emotion {x!r}; one of {LABELS}')
    return s


# ------------------------------------------------------------------ runtime decision policy

class EmotionDecider:
    """Per-reply decision with hysteresis, fed the calibrated class probabilities after each
    clause (cumulative reply text).

    * first clause of a reply: the top class if its probability >= min_conf, else neutral;
    * later clauses: switch only if the new top class has >= switch_conf AND beats the current
      emotion's probability by >= margin (no flicker between clauses of one reply);
    * an emotion that lost its support goes back to neutral: its probability fell below LOST = 1/6, i.e. below pure
      guessing among the six classes, while nothing else is sure enough to replace it.
    """
    LOST = 1.0 / NUM_LABELS

    def __init__(self, min_conf=0.5, switch_conf=0.65, margin=0.2, fallback='neutral'):
        self.min_conf, self.switch_conf, self.margin = float(min_conf), float(switch_conf), float(margin)
        self.fallback = label_name(fallback)
        self.current = None

    def reset(self):
        self.current = None

    def update(self, probs) -> dict:
        p = [float(x) for x in probs]
        top = max(range(len(p)), key=p.__getitem__)
        label, conf = LABELS[top], p[top]
        if self.current is None:
            new = label if conf >= self.min_conf else self.fallback
            reason = 'first' if new == label else f'first<{self.min_conf}'
        elif label == self.current:
            new, reason = self.current, 'same'
        elif conf >= self.switch_conf and conf - p[LABEL_INDEX[self.current]] >= self.margin:
            new, reason = label, 'switch'
        elif self.current != self.fallback and p[LABEL_INDEX[self.current]] < self.LOST:
            new, reason = self.fallback, 'lost support'
        else:
            new, reason = self.current, 'hold'
        changed = new != self.current
        self.current = new
        return {'emotion': new, 'top': label, 'p': round(conf, 4), 'changed': changed, 'reason': reason,
                'probs': [round(x, 4) for x in p]}

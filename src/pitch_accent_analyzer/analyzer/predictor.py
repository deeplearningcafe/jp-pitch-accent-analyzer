import re
import pykakasi
import pyopenjtalk
import os
import csv
import difflib

try:
    import MeCab
except ImportError:
    MeCab = None

SMALL_KANA = set(
    [
        "ャ",
        "ュ",
        "ョ",
        "ァ",
        "ィ",
        "ゥ",
        "ェ",
        "ォ",
        "ゃ",
        "ゅ",
        "ょ",
        "ぁ",
        "ぃ",
        "ぅ",
        "ぇ",
        "ぉ",
    ]
)


def split_katakana_into_moras(katakana: str) -> list[str]:
    """
    Groups a clean Katakana string into individual linguistic moras.
    Combines small kana (e.g., ャ, ュ, ョ) with their preceding base character.

    Args:
        katakana (str): Clean Katakana string without punctuation.

    Returns:
        list[str]: Sequence of individual moras.
    """

    moras = []
    for char in katakana:
        if char in SMALL_KANA and moras:
            moras[-1] += char
        else:
            moras.append(char)
    return moras


def generate_bracketed_from_unidic(kana: str, accent_type: str) -> str:
    """
    Synthesizes a bracketed pitch notation string from a standard Katakana
    pronunciation string and its UniDic accent nucleus position.

    Args:
        kana (str): Standard Katakana pronunciation.
        accent_type (str): Accent nucleus position (e.g. '0', '2,3', '*').

    Returns:
        str: Bracketed representation (e.g., 'ヒ[ト]ムカシ').
    """
    if not kana or kana == "*":
        return kana

    if "[" in kana or "]" in kana:
        return kana

    if not accent_type or accent_type == "*":
        return kana

    # Multiple accents, first used (e.g., '2,3' -> 2)
    match = re.match(r"^(\d+)", accent_type)
    if not match:
        return kana

    n = int(match.group(1))
    moras = split_katakana_into_moras(kana)
    m_len = len(moras)

    if m_len <= 1:
        return kana

    if n == 0:
        # Heiban: pitch rises after first mora
        return moras[0] + "[" + "".join(moras[1:])
    elif n == 1:
        # Atamadaka: pitch drops after first mora
        return moras[0] + "]" + "".join(moras[1:])
    else:
        # Nakadaka / Odaka
        if n < m_len:
            return moras[0] + "[" + "".join(moras[1:n]) + "]" + "".join(moras[n:])
        else:
            return moras[0] + "[" + "".join(moras[1:]) + "]"


class LocalMeCabTdMelodic:
    """
    Natively parses text using a custom compiled UniDic-tdmelodic
    dictionary directory via mecab-python3.
    """

    def __init__(self, dict_dir: str):
        """
        Initializes MeCab tagger using the custom compiled dictionary path.

        Args:
            dict_dir (str): Directory where char.bin, sys.dic, etc. are located.
        """
        self.tagger = None
        if MeCab and os.path.isdir(dict_dir):
            MECABRC_PATH = "/etc/mecabrc"
            try:
                self.tagger = MeCab.Tagger(f"-d {dict_dir} -r {MECABRC_PATH}")
            except Exception as e:
                print(f"Warning: Failed to load local MeCab dictionary: {e}")

    def is_available(self) -> bool:
        """Returns True if MeCab and dictionary are successfully loaded."""
        return self.tagger is not None

    def infer(self, text: str) -> str:
        """
        Parses mixed Kanji text and extracts combined bracketed pronunciation.

        Args:
            text (str): Input Japanese sentence.

        Returns:
            str: Full bracketed string (e.g., ジ[ンコーチ]ノーノ...)
        """
        if not self.is_available():
            return ""

        node = self.tagger.parseToNode(text)
        bracketed_parts = []

        while node:
            if node.surface:
                features = list(csv.reader([node.feature]))[0]
                pron = None

                for f in features:
                    if "[" in f or "]" in f:
                        pron = f
                        break

                # UniDic parsing and rule construction
                if not pron:
                    standard_pron = None
                    if len(features) > 9:
                        standard_pron = features[9]

                    if not standard_pron or standard_pron == "*":
                        standard_pron = node.surface

                    accent_type = "*"
                    if len(features) >= 24:
                        # features[-3] is accent type
                        accent_type = features[-3]

                    pron = generate_bracketed_from_unidic(standard_pron, accent_type)

                bracketed_parts.append(pron)
            node = node.next

        return "".join(bracketed_parts)


class AccentPredictor:
    """
    Predicts theoretical pitch accent (High/Low) for Japanese text
    by parsing context labels directly from pyopenjtalk, or parsing
    bracketed prosodic representations from tdmelodic.
    """

    def __init__(self, local_dic_dir: str = "data/tdmelodic_dic"):
        """
        Initializes the predictor with standard configuration.
        """
        self.run_marine = True
        self.tdmelodic_local = LocalMeCabTdMelodic(local_dic_dir)
        self.kks = pykakasi.kakasi()

    def predict_from_bracketed(
        self, bracketed_text: str
    ) -> tuple[list[str], list[bool]]:
        """
        Parses a tdmelodic/PronSteering style bracketed Katakana string
        into individual moras and their pitch accent states.

        Args:
            bracketed_text (str): E.g. "キ[カイガ]クシュー"

        Returns:
            tuple[list[str], list[bool]]: Clean moras and their pitch states.
        """
        if not bracketed_text:
            return [], []

        tokens = []

        i = 0
        n = len(bracketed_text)
        while i < n:
            char = bracketed_text[i]
            if char in ["[", "]"]:
                tokens.append(char)
                i += 1
            else:
                next_char = bracketed_text[i + 1] if i + 1 < n else ""
                if next_char in SMALL_KANA:
                    tokens.append(char + next_char)
                    i += 2
                else:
                    tokens.append(char)
                    i += 1

        moras = []
        pitches = []
        current_high = False

        for idx, token in enumerate(tokens):
            if token == "[":
                current_high = True
            elif token == "]":
                current_high = False
            else:
                # Atamadaka: a mora followed by ']' must be High
                is_followed_by_fall = idx + 1 < len(tokens) and tokens[idx + 1] == "]"

                if is_followed_by_fall:
                    mora_pitch = True
                else:
                    mora_pitch = current_high

                moras.append(token)
                pitches.append(mora_pitch)

        return moras, pitches

    def predict_mora_pitches(self, text: str) -> tuple[list[str], list[bool]]:
        """
        Extracts the sequence of spoken moras and their corresponding
        theoretical pitch levels (True=High, False=Low) from pyopenjtalk.

        Args:
            text (str): Input Japanese text (Kanji, Kana, etc.).

        Returns:
            tuple[list[str], list[bool]]: Clean moras and their pitch states.
        """
        if not text.strip():
            return [], []

        try:
            labels = pyopenjtalk.extract_fullcontext(text, run_marine=self.run_marine)
        except TypeError:
            labels = pyopenjtalk.extract_fullcontext(text)

        # TODO: this returns the whole kana, could be use for the kanji mapping
        katakana = pyopenjtalk.g2p(text, kana=True)
        katakana_clean = "".join(
            c for c in katakana if c not in ["、", "。", "！", "？", " ", "　"]
        )
        expected_moras = split_katakana_into_moras(katakana_clean)

        # Parse labels to extract the pitch of each mora.
        mora_pitches = []
        last_p2 = None

        for label in labels:
            ph_match = re.search(r"\-(.*?)\+", label)
            if not ph_match:
                continue
            ph = ph_match.group(1)

            if ph in ["sil", "pau"]:
                continue

            # Extract accent phrase info: /A:p1+p2+p3
            # p1: distance to accent nucleus (can be negative)
            # p2: mora index in current phrase
            # p3: remaining moras in phrase
            a_match = re.search(r"/A:([0-9\-]+)\+([0-9]+)\+([0-9]+)", label)
            if not a_match:
                continue

            p1 = int(a_match.group(1))
            p2 = int(a_match.group(2))

            # When p2 changes, we've moved to a new mora
            if p2 != last_p2:
                if p1 > 0:
                    is_high = False
                elif p1 < 0 and p2 == 1:
                    # Before the nucleus, and it is the first mora
                    is_high = False
                else:
                    # At the nucleus, or mora 2+ before the nucleus
                    is_high = True

                mora_pitches.append(is_high)
                last_p2 = p2

        # Align length differences
        if len(mora_pitches) < len(expected_moras):
            mora_pitches.extend([False] * (len(expected_moras) - len(mora_pitches)))
        elif len(mora_pitches) > len(expected_moras):
            mora_pitches = mora_pitches[: len(expected_moras)]

        return expected_moras, mora_pitches

    def predict_tdmelodic_pitches(self, text: str) -> tuple[list[str], list[bool]]:
        """
        Predicts phonetic moras and their pitches using tdmelodic.
        Attempts local native MeCab compilation

        Args:
            text (str): Input Japanese sentence/phrase (Kanji/mixed).

        Returns:
            tuple[list[str], list[bool]]: Clean moras and their pitch states.
        """
        bracketed_str = ""
        print(f"Mecab is is_available {self.tdmelodic_local.is_available()}")

        if self.tdmelodic_local.is_available():
            bracketed_str = self.tdmelodic_local.infer(text)
            print(f"Pred from tdmelodic {bracketed_str}")

        if not bracketed_str:
            return [], []

        return self.predict_from_bracketed(bracketed_str)

    def _align_compound(self, orig_str: str, target_kana: str) -> list[str]:
        """
        Aligns target compound kana with the characters/kanjis in orig_str
        using SequenceMatcher, then falls back to proportional gap-filling.

        Args:
            orig_str (str): Original Kanji/mixed string.
            target_kana (str): Combined Target Katakana reading.

        Returns:
            list[str]: Segmented Katakana mappings for each character in input.
        """
        ind_readings = []
        for char in orig_str:
            res = self.kks.convert(char)
            cand = res[0]["kana"] if res else char
            ind_readings.append(cand)

        # kanji to idx of final reading
        char_intervals = []
        curr_idx = 0
        for r in ind_readings:
            char_intervals.append((curr_idx, curr_idx + len(r)))
            curr_idx += len(r)
        readings = "".join(ind_readings)

        matcher = difflib.SequenceMatcher(None, target_kana, readings)
        matching_blocks = [b for b in matcher.get_matching_blocks() if b.size > 0]

        mapped_readings = [None] * len(orig_str)
        mapped_intervals = [None] * len(orig_str)

        # exact matches
        for i, (b_start, b_end) in enumerate(char_intervals):
            for block in matching_blocks:
                if block.b <= b_start and b_end <= block.b + block.size:
                    a_start = block.a + (b_start - block.b)
                    a_end = a_start + (b_end - b_start)
                    mapped_intervals[i] = (a_start, a_end)
                    mapped_readings[i] = target_kana[a_start:a_end]
                    break

        unmapped_blocks = []
        current_block = []
        # loop the orig kanjis to get chars without mapping
        for i in range(len(orig_str)):
            if mapped_readings[i] is None:
                current_block.append(i)
            else:
                if current_block:
                    unmapped_blocks.append(current_block)
                    current_block = []
        if current_block:
            unmapped_blocks.append(current_block)

        # handle leftover
        L = len(target_kana)
        for block in unmapped_blocks:
            prev_idx = block[0] - 1
            a_prev_end = 0
            if prev_idx >= 0:
                for p in range(prev_idx, -1, -1):
                    if mapped_intervals[p] is not None:
                        a_prev_end = mapped_intervals[p][1]
                        break

            next_idx = block[-1] + 1
            a_next_start = L
            if next_idx < len(orig_str):
                for n in range(next_idx, len(orig_str)):
                    if mapped_intervals[n] is not None:
                        a_next_start = mapped_intervals[n][0]
                        break

            if a_prev_end > a_next_start:
                a_prev_end = a_next_start

            target_sub = target_kana[a_prev_end:a_next_start]
            K = len(block)
            if K > 0:
                if not target_sub:
                    for i in block:
                        mapped_readings[i] = ""
                else:
                    div = len(target_sub) // K
                    for idx_in_block, i in enumerate(block):
                        start = idx_in_block * div
                        if idx_in_block == K - 1:
                            end = len(target_sub)
                        else:
                            end = (idx_in_block + 1) * div
                        mapped_readings[i] = target_sub[start:end]

        return mapped_readings

    def get_character_readings(self, text: str) -> list[str]:
        """
        Generates context-aware Katakana readings for each individual character
        in the input text by aligning pykakasi's compound G2P outputs.

        Args:
            text (str): Input mixed Japanese text.

        Returns:
            list[str]: Character-aligned context-correct readings.
        """
        result = self.kks.convert(text)
        char_readings = []

        for item in result:
            orig = item["orig"]
            kana = item["kana"]

            n = len(orig)
            if n == 1:
                char_readings.append(kana)
                continue

            ind_readings = []
            for char in orig:
                res = self.kks.convert(char)
                cand = res[0]["kana"] if res else char
                ind_readings.append(cand)

            if "".join(ind_readings) == kana:
                char_readings.extend(ind_readings)
            else:
                # Sequence-matcher based alignment for phonological changes
                print(orig, kana)
                aligned_parts = self._align_compound(orig, kana)
                char_readings.extend(aligned_parts)

        return char_readings

    def decompose_to_mora_spans(
        self, text: str, character_spans: list[dict]
    ) -> list[dict]:
        """
        Decomposes aligned character spans (supporting multi-character ASR
        tokens) into mora-level phonetic spans.

        Args:
            text (str): Input mixed Kanji-Kana text.
            character_spans (list[dict]): Aligned character-level spans.

        Returns:
            list[dict]: Flattened mora-level spans with 'char' (mora),
                        'kanji' (original character), 'start', and 'end'.
        """
        if not character_spans:
            return []

        # Filter out common CTC padding/blank/control tokens
        pad_tokens = {"[PAD]", "<pad>", "|", "<s>", "</s>", "<unk>"}
        genuine_chars = [
            span["char"] for span in character_spans if span["char"] not in pad_tokens
        ]

        # If all genuine chars are ASCII, it's a phoneme sequence (Pydomino)
        is_phoneme = all(c.isascii() for c in genuine_chars) if genuine_chars else False

        if is_phoneme:
            return self._decompose_phoneme_spans(text, character_spans)

        # absorb padding gaps
        cleaned_spans = []
        for idx, span in enumerate(character_spans):
            char = span["char"]
            if char in pad_tokens:
                # Skip the first pad
                if idx == 0:
                    continue
                # Halve the trailing pad
                if idx == len(character_spans) - 1:
                    if cleaned_spans:
                        start_t = span["start"]
                        end_t = span["end"]
                        half_end = start_t + (end_t - start_t) / 2.0
                        cleaned_spans[-1]["end"] = half_end
                else:
                    if cleaned_spans:
                        cleaned_spans[-1]["end"] = span["end"]
            else:
                cleaned_spans.append(dict(span))

        char_readings = self.get_character_readings(text)
        preliminary_spans = []

        char_idx = 0

        for span in cleaned_spans:
            span_char = span["char"]
            start = span["start"]
            end = span["end"]
            score = span.get("score", 1.0)

            # Extract phonetic segments representing characters in this span
            span_len = len(span_char)
            span_kana_parts = []
            for i in range(span_len):
                idx = char_idx + i
                if idx < len(char_readings):
                    span_kana_parts.append(char_readings[idx])

            char_idx += span_len
            span_kana = "".join(span_kana_parts)

            # Subdivide span duration across phonetic moras
            moras = split_katakana_into_moras(span_kana)
            if not moras:
                moras = [span_char]

            n_moras = len(moras)
            duration = end - start
            mora_duration = duration / n_moras

            for j, mora in enumerate(moras):
                m_start = start + j * mora_duration
                m_end = start + (j + 1) * mora_duration

                # Approximate index mapping back to original Kanji character
                c_idx = j * span_len // n_moras
                kanji_char = span_char[c_idx] if c_idx < span_len else span_char[-1]

                preliminary_spans.append(
                    {
                        "char": mora,
                        "kanji": kanji_char,
                        "start": m_start,
                        "end": m_end,
                        "score": score,
                    }
                )

        # Merge small kana
        small_kana = {
            "ゃ",
            "ゅ",
            "ょ",
            "ぁ",
            "ぃ",
            "ぅ",
            "ぇ",
            "ぉ",
            "ャ",
            "ュ",
            "ョ",
            "ァ",
            "ィ",
            "ゥ",
            "ェ",
            "ォ",
        }

        merged_spans = []
        for span in preliminary_spans:
            char = span["char"]

            if char in small_kana and merged_spans:
                prev_span = merged_spans[-1]
                prev_span["char"] += char
                prev_span["end"] = span["end"]
                prev_span["score"] = (prev_span["score"] + span.get("score", 1.0)) / 2.0
                if "kanji" in prev_span and "kanji" in span:
                    prev_span["kanji"] += span["kanji"]
            else:
                merged_spans.append(dict(span))

        return merged_spans

    def _decompose_phoneme_spans(
        self, text: str, phoneme_spans: list[dict]
    ) -> list[dict]:
        """
        Groups phoneme-level alignments into exact mora spans, pairing
        them with text character context mappings.
        """
        char_readings = self.get_character_readings(text)
        text_moras = []
        for orig_char, reading in zip(text, char_readings):
            moras = split_katakana_into_moras(reading)
            for m in moras:
                text_moras.append({"char": m, "kanji": orig_char})

        consonants = {
            "ry",
            "r",
            "my",
            "m",
            "ny",
            "n",
            "j",
            "z",
            "by",
            "b",
            "dy",
            "d",
            "gy",
            "g",
            "ky",
            "k",
            "ch",
            "ts",
            "sh",
            "s",
            "hy",
            "h",
            "v",
            "f",
            "py",
            "p",
            "t",
            "y",
            "w",
        }
        vowels = {"a", "i", "u", "e", "o", "I", "U"}
        special = {"N", "cl"}

        aligned_moras = []
        current_consonants = []
        mora_start = None

        # create mora spans
        for span in phoneme_spans:
            ph = span["char"]
            start = span["start"]
            end = span["end"]

            # Exclude silence tags 'pau' but use boundaries
            if ph == "pau":
                # at audio end
                if current_consonants and mora_start is not None:
                    aligned_moras.append({"start": mora_start, "end": start})
                    current_consonants = []
                    mora_start = None
                continue

            if ph in consonants:
                if not current_consonants:
                    mora_start = start
                current_consonants.append(ph)
            elif ph in vowels:
                if mora_start is None:
                    mora_start = start
                current_consonants.append(ph)
                aligned_moras.append({"start": mora_start, "end": end})
                current_consonants = []
                mora_start = None
            elif ph in special:
                if current_consonants and mora_start is not None:
                    aligned_moras.append({"start": mora_start, "end": start})
                    current_consonants = []
                aligned_moras.append({"start": start, "end": end})
                mora_start = None

        mora_spans = []
        n_text = len(text_moras)
        n_align = len(aligned_moras)

        # pair with G2P outputs
        if n_text == n_align:
            for t_mora, a_mora in zip(text_moras, aligned_moras):
                print(
                    f"{t_mora['char']} :  in Time ({a_mora['start']}:{a_mora['end']})"
                )
                mora_spans.append(
                    {
                        "char": t_mora["char"],
                        "kanji": t_mora["kanji"],
                        "start": a_mora["start"],
                        "end": a_mora["end"],
                        "score": 1.0,
                    }
                )
        else:
            # proportional segmentation if G2P mismatch
            print(
                f"[pydomino] Warning: Mora count mismatch. "
                f"Text: {n_text}, Aligned: {n_align}. Falling back..."
            )
            if aligned_moras:
                total_start = aligned_moras[0]["start"]
                total_end = aligned_moras[-1]["end"]
            else:
                total_start = phoneme_spans[0]["start"]
                total_end = phoneme_spans[-1]["end"]

            duration = total_end - total_start
            mora_duration = duration / n_text if n_text > 0 else 0.0
            for idx, t_mora in enumerate(text_moras):
                mora_spans.append(
                    {
                        "char": t_mora["char"],
                        "kanji": t_mora["kanji"],
                        "start": total_start + idx * mora_duration,
                        "end": total_start + (idx + 1) * mora_duration,
                        "score": 1.0,
                    }
                )

        return mora_spans

import re
import demoji
import neologdn


class TextProcessor:
    """
    Handles Natural Language Processing and text normalization tasks
    for Japanese subtitles.
    """

    @staticmethod
    def extract_main_text(
        line: str | None = None, remove_brackets: bool = False
    ) -> str:
        """
        Normalizes Japanese text by removing noise, URLs, emojis, and
        standardizing character widths.

        Args:
            line (str, optional): The raw text to normalize. Defaults to None.
            remove_brackets (bool, optional): If True, removes parentheses
                (both half and full width) and their contents. Defaults to
                False to preserve speaker context for LLM translation.

        Returns:
            str: The cleaned and normalized text.
        """
        if not line:
            return ""

        text = line.strip()

        translation_table = str.maketrans(
            {"\n": "", "\t": "", "\r": "", "\u3000": "", "《": "", "》": ""}
        )
        text = text.translate(translation_table)

        # Remove URLs
        text = re.sub(r"https?://[\w/:%#\$&\?\.\=\+\-]+", "", text)

        text = demoji.replace(string=text, repl="")

        text = neologdn.normalize(text)

        text = text.lower()

        if remove_brackets:
            # Matches standard (), full-width （）, and Japanese brackets 【】
            pattern = r"[\(（【][^()（）【】]*[\)）】]"
            text = re.sub(pattern, "", text)

        return text

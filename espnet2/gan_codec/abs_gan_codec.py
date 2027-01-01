# Copyright 2024 Jiatong Shi
#  Apache 2.0  (http://www.apache.org/licenses/LICENSE-2.0)

"""GAN-based Neural Codec abstrast class."""

import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple, Union

import torch


class AbsGANCodec(ABC, torch.nn.Module):
    """GAN-based Neural Codec model abstract class."""

    @abstractmethod
    def meta_info(self) -> Dict[str, Any]:
        """Return meta information of the codec."""
        raise NotImplementedError

    @abstractmethod
    def forward(
        self,
        forward_generator,
        *args,
        **kwargs,
    ) -> Dict[str, Union[torch.Tensor, Dict[str, torch.Tensor], int]]:
        """Return generator or discriminator loss."""
        raise NotImplementedError

    @abstractmethod
    def _encode(
        self, x: torch.Tensor, **options
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Encode audio. Each codec implements this with its own options.

        Options are named arguments, so an unsupported one raises TypeError.

        Args:
            x (Tensor): Audio (B, 1, T).

        Returns:
            Tensor: Codes (N_stream, B, F).
            Dict[str, Any]: What ``_decode`` needs besides the codes, for example
                the input level that the codec divides out. Empty for most codecs.
        """
        raise NotImplementedError

    @abstractmethod
    def _decode(self, codes: torch.Tensor, side_info: Dict[str, Any]) -> torch.Tensor:
        """Decode codes. Each codec implements this.

        Args:
            codes (Tensor): Codes (N_stream, B, F).
            side_info (Dict[str, Any]): What ``_encode`` returned, or an empty
                dict when only the codes are available.

        Returns:
            Tensor: Audio (B, 1, T'), where T' is at least the input length.
        """
        raise NotImplementedError

    def encode(
        self, x: torch.Tensor, return_side_info: bool = False, **options
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, Any]]]:
        """Encode audio into codes.

        Everything that the codes do not hold and the decoder can use is in
        ``side_info``. Pass it to ``decode`` to rebuild the input with its
        original length and level::

            wav = codec.decode(*codec.encode(x, return_side_info=True))

        Args:
            x (Tensor): Audio (B, 1, T).
            return_side_info (bool): Also return the side information.
            **options: Codec-specific options such as ``target_bw``.

        Returns:
            Tensor: Codes (N_stream, B, F).
            Dict[str, Any]: Only with ``return_side_info``. ``length`` is the
                number of input samples T. The other keys depend on the codec.
        """
        if x.dim() != 3 or 0 in x.shape:
            raise ValueError(f"audio must be nonempty (B, 1, T), got {tuple(x.shape)}")
        codes, side_info = self._encode(x, **options)
        if return_side_info:
            return codes, {"length": x.size(-1), **side_info}
        return codes

    def decode(
        self, codes: torch.Tensor, side_info: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """Decode codes into audio.

        Args:
            codes (Tensor): Codes (N_stream, B, F).
            side_info (Optional[Dict[str, Any]]): The side information from
                ``encode``. Without it, the audio keeps the frame padding.

        Returns:
            Tensor: Audio (B, 1, T).
        """
        side_info = side_info or {}
        return self._decode(codes, side_info)[..., : side_info.get("length")]

    def inference(self, x: torch.Tensor, **options) -> Dict[str, torch.Tensor]:
        """Encode and decode audio. Deprecated: call ``encode`` and ``decode``."""
        warnings.warn(
            "inference() of codecs is deprecated. Use encode() and decode().",
            FutureWarning,
            stacklevel=2,
        )
        codes, side_info = self.encode(x, return_side_info=True, **options)
        return {"wav": self.decode(codes, side_info), "codec": codes}

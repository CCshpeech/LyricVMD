"""Read PMX morph names without importing geometry or executing model content."""

import struct

MOUTHS = "あいうえおん"


class PmxReader:
    def __init__(self, stream):
        self.stream = stream
        self.size = stream.seek(0, 2)
        stream.seek(0)

    def read(self, count):
        data = self.stream.read(count)
        if len(data) != count:
            raise ValueError("Truncated PMX file")
        return data

    def skip(self, count):
        if count < 0 or self.stream.tell() + count > self.size:
            raise ValueError("Invalid PMX section length")
        self.stream.seek(count, 1)

    def integer(self):
        return struct.unpack("<i", self.read(4))[0]

    def count(self):
        value = self.integer()
        if not 0 <= value <= self.size - self.stream.tell():
            raise ValueError("Invalid PMX item count")
        return value

    def text(self, decode=False):
        length = self.integer()
        if not decode:
            self.skip(length)
        elif 0 <= length <= min(2**20, self.size - self.stream.tell()):
            return self.read(length).decode(self.encoding)
        else:
            raise ValueError("Invalid PMX text length")

    def names(self):
        if self.read(4) != b"PMX ":
            raise ValueError("Expected a PMX file")
        version = struct.unpack("<f", self.read(4))[0]
        if min(abs(version-2), abs(version-2.1)) > 1e-5 or self.read(1) != b"\x08":
            raise ValueError("Unsupported PMX version or header")
        enc, uv, vertex, texture, material, bone, morph, rigid = self.read(8)
        if enc not in (0, 1) or uv > 4 or set((vertex, texture, material, bone, morph, rigid)) - {1, 2, 4}:
            raise ValueError("Invalid PMX index sizes")
        self.encoding = ("utf-16-le", "utf-8")[enc]
        name = self.text(True)
        for _ in range(3):
            self.text()

        skinning = (bone, 2*bone+4, 4*bone+16, 2*bone+40, 4*bone+16)
        for _ in range(self.count()):
            self.skip(32 + 16*uv)
            kind = self.read(1)[0]
            if kind >= len(skinning):
                raise ValueError("Invalid PMX skinning type")
            self.skip(skinning[kind] + 4)
        self.skip(self.count()*vertex)
        for _ in range(self.count()):
            self.text()
        for _ in range(self.count()):
            self.text()
            self.text()
            self.skip(65 + 2*texture)
            self.skip(1)  # sphere mode
            shared_toon = self.read(1)[0]
            if shared_toon not in (0, 1):
                raise ValueError("Invalid PMX toon flag")
            self.skip(1 if shared_toon else texture)
            self.text()
            self.skip(4)
        for _ in range(self.count()):
            self.text()
            self.text()
            self.skip(12 + bone + 4)
            flags = struct.unpack("<H", self.read(2))[0]
            self.skip(bone if flags & 0x0001 else 12)
            if flags & 0x0300:
                self.skip(bone + 4)
            if flags & 0x0400:
                self.skip(12)
            if flags & 0x0800:
                self.skip(24)
            if flags & 0x2000:
                self.skip(4)
            if flags & 0x0020:
                self.skip(bone + 8)
                for _ in range(self.count()):
                    self.skip(bone)
                    if self.read(1)[0]:
                        self.skip(24)
        sizes = (morph+4, vertex+12, bone+28, *([vertex+16]*5), material+113, morph+4, rigid+25)
        names = set()
        for _ in range(self.count()):
            names.add(self.text(True))
            self.text()
            self.skip(1)
            kind = self.read(1)[0]
            if kind >= len(sizes):
                raise ValueError("Unsupported PMX morph type")
            self.skip(self.count()*sizes[kind])
        return {"name": name, "morph_count": len(names), "mouths": {char: char in names for char in MOUTHS}}


def inspect(path):
    with path.open("rb") as stream:
        return PmxReader(stream).names()

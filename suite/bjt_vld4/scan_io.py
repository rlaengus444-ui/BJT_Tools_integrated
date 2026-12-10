import base64
import math
import os
from pathlib import Path
import struct
import tempfile
from contextlib import contextmanager
from xml.etree.ElementTree import ParseError

from defusedxml.ElementTree import DefusedXMLParser
from defusedxml.common import DefusedXmlException
import zstandard


SIGNATURE = b"KEYENCE VLANALYZER\x00\x00"
BITMAP_OFFSET = 56
MAX_XML_BYTES = 512 * 1024 * 1024
SERIAL = "{http://schemas.microsoft.com/2003/10/Serialization/}"
ARRAY = "{http://schemas.microsoft.com/2003/10/Serialization/Arrays}"
MODEL = "{http://schemas.datacontract.org/2004/07/TypeMarkedSerializations}"
XSI = "{http://www.w3.org/2001/XMLSchema-instance}"
ROOT = MODEL + "C340BDDF-55A6-44A8-BD48-AA8622D0E8F4"
SCAN_PATH = (
    "AnalysisModel", "MeasurementDataHolder", "PerMeasurement",
    "MeshElement-C067294A-0DFA-4DFB-AF0B-6D6E354AD93E",
    "ModelMesh", "_meshDataModel",
)

VERTEX_STRIDE = 32  # float32 XYZ, normal XYZ, and two additional fields
POSITION = struct.Struct("<3f")
INDICES = struct.Struct("<3I")
FACET = struct.Struct("<12fH")


class ConversionError(Exception):
    """An input or output error that can be shown directly to the user."""


class OperationCancelled(ConversionError):
    pass


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise OperationCancelled("작업을 중단했습니다.")


def read_document(source, cancel=None):
    with source.open("rb") as stream:
        header = stream.read(BITMAP_OFFSET + 14)
        if not header.startswith(SIGNATURE):
            raise ConversionError("KEYENCE VL 분석 파일이 아닙니다.")
        if len(header) < BITMAP_OFFSET + 14:
            raise ConversionError("파일 헤더가 잘려 있습니다.")
        if struct.unpack_from("<II", header, 20) != (1, 2):
            raise ConversionError("이 VLD4 파일 버전은 지원하지 않습니다.")

        bitmap_size = struct.unpack_from("<I", header, BITMAP_OFFSET + 2)[0]
        if header[BITMAP_OFFSET:BITMAP_OFFSET + 2] != b"BM" or bitmap_size < 54:
            raise ConversionError("VLD4 미리보기 헤더를 읽을 수 없습니다.")
        stream.seek(BITMAP_OFFSET + bitmap_size)
        if stream.read(4) != b"\x28\xb5\x2f\xfd":
            raise ConversionError("지원되는 VLD4 압축 데이터를 찾을 수 없습니다.")
        stream.seek(-4, os.SEEK_CUR)

        decoder = zstandard.ZstdDecompressor(max_window_size=128 * 1024 * 1024).decompressobj()
        parser = DefusedXMLParser(forbid_dtd=True)
        expanded_size = 0
        try:
            while compressed := stream.read(8192):
                check_cancel(cancel)
                data = decoder.decompress(compressed)
                expanded_size += len(data)
                if expanded_size > MAX_XML_BYTES:
                    raise ConversionError("압축을 푼 데이터가 512 MiB를 초과합니다.")
                parser.feed(data)
                if decoder.eof:
                    if decoder.unused_data or stream.read(1):
                        raise ConversionError("압축 데이터 뒤에 알 수 없는 내용이 있습니다.")
                    return parser.close()
        except (zstandard.ZstdError, DefusedXmlException, ParseError) as exc:
            raise ConversionError("VLD4 내부 데이터를 읽을 수 없습니다.") from exc
        raise ConversionError("VLD4 압축 데이터가 잘려 있습니다.")


def read_scan(root):
    if root.tag != ROOT:
        raise ConversionError("지원되는 KEYENCE 분석 데이터 구조가 아닙니다.")

    by_id = {
        node.attrib[SERIAL + "Id"]: node
        for node in root.iter() if SERIAL + "Id" in node.attrib
    }

    def resolve(node):
        reference = node.get(SERIAL + "Ref")
        return by_id[reference] if reference is not None else node

    def fields(item):
        collection = item.find(MODEL + "Value")
        if collection is None:
            raise KeyError("Value")
        return {
            resolve(pair[0]).text: resolve(pair[1])
            for pair in collection.findall(ARRAY + "KeyValueOfstringanyType")
        }

    def read_buffer(node):
        if node.get(XSI + "type", "").rsplit(":", 1)[-1] != "base64Binary":
            raise ValueError("Expected a base64 mesh buffer")
        return base64.b64decode(node.text or "", validate=True)

    try:
        item = root
        for key in SCAN_PATH:
            item = fields(item)[key]
        mesh = fields(item)
        vertices = read_buffer(mesh["Vertex"])
        indices = read_buffer(mesh["Index"])
    except (KeyError, IndexError, ValueError) as exc:
        raise ConversionError("지원되는 스캔 메시에서 정점과 삼각형을 읽을 수 없습니다.") from exc

    if not vertices or len(vertices) % VERTEX_STRIDE:
        raise ConversionError("정점 데이터가 없거나 지원되는 형식과 다릅니다.")
    if not indices or len(indices) % INDICES.size:
        raise ConversionError("삼각형 인덱스가 없거나 지원되는 형식과 다릅니다.")
    return vertices, indices


def write_facets(stream, vertices, indices, cancel=None):
    triangle_count = len(indices) // INDICES.size
    stream.write(b"KEYENCE VL scan mesh".ljust(80, b"\x00"))
    stream.write(struct.pack("<I", triangle_count))
    vertex_count = len(vertices) // VERTEX_STRIDE
    for position, (i, j, k) in enumerate(INDICES.iter_unpack(indices)):
        if position % 4096 == 0:
            check_cancel(cancel)
        if max(i, j, k) >= vertex_count:
            raise ConversionError("삼각형이 파일에 없는 정점을 참조합니다.")
        a = POSITION.unpack_from(vertices, i * VERTEX_STRIDE)
        b = POSITION.unpack_from(vertices, j * VERTEX_STRIDE)
        c = POSITION.unpack_from(vertices, k * VERTEX_STRIDE)
        ux, uy, uz = (b[axis] - a[axis] for axis in range(3))
        vx, vy, vz = (c[axis] - a[axis] for axis in range(3))
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        length = math.hypot(nx, ny, nz)
        if not math.isfinite(length):
            raise ConversionError("메시에 유효하지 않은 좌표가 있습니다.")
        normal = (nx / length, ny / length, nz / length) if length else (0, 0, 0)
        stream.write(FACET.pack(*normal, *a, *b, *c, 0))
    return triangle_count


def load_vld4(source, cancel=None):
    if source.suffix.lower() != ".vld4":
        raise ConversionError(".vld4 파일을 선택하세요.")
    return read_scan(read_document(source, cancel))


@contextmanager
def atomic_output(destination, overwrite=False, *, text=False):
    options = {"encoding": "utf-8-sig", "newline": ""} if text else {}
    stream = tempfile.NamedTemporaryFile(
        mode="w" if text else "wb", dir=destination.parent,
        prefix="vld4-", suffix=".tmp", delete=False, **options,
    )
    temporary = Path(stream.name)
    try:
        with stream:
            yield stream
        if overwrite:
            os.replace(temporary, destination)
        elif os.name == "nt":
            os.rename(temporary, destination)
        else:
            os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_stl(destination, buffers, overwrite=False, *, cancel=None):
    if destination.suffix.lower() != ".stl":
        raise ConversionError("저장 파일의 확장자를 .stl로 지정하세요.")
    with atomic_output(destination, overwrite) as stream:
        triangle_count = write_facets(stream, *buffers, cancel)
        check_cancel(cancel)
    return triangle_count

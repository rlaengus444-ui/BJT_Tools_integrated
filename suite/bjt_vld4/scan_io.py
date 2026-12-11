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
import numpy as np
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
STEP_SUFFIXES = (".step", ".stp")
MODEL_SUFFIXES = (".vld4", *STEP_SUFFIXES, ".stl")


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


def load_stl(source, cancel=None):
    """Read binary or ASCII STL coordinates as millimeters."""
    facet_dtype = np.dtype([
        ("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attributes", "<u2"),
    ])
    check_cancel(cancel)
    with source.open("rb") as stream:
        header = stream.read(84)
        count = struct.unpack_from("<I", header, 80)[0] if len(header) == 84 else 0
        if not count or os.fstat(stream.fileno()).st_size != 84 + count * facet_dtype.itemsize:
            word = header.removeprefix(b"\xef\xbb\xbf").lower().split(maxsplit=1)[:1]
            if word == [b"solid"]:
                stream.seek(0)
                return load_ascii_stl(stream, cancel)
            raise ConversionError("STL 파일 형식이 올바르지 않거나 데이터가 잘려 있습니다.")
        facets = np.fromfile(stream, dtype=facet_dtype, count=count)
    if len(facets) != count:
        raise ConversionError("STL 삼각형 데이터가 잘려 있습니다.")
    check_cancel(cancel)
    vertices = facets["vertices"].reshape(-1, 3)
    if not np.isfinite(vertices).all():
        raise ConversionError("STL에 유효하지 않은 좌표가 있습니다.")
    points, indices = np.unique(vertices, axis=0, return_inverse=True)
    check_cancel(cancel)
    return points, indices.astype(np.int32).reshape(-1, 3)


def load_ascii_stl(stream, cancel):
    from trimesh import load_mesh

    # The text loader can return the finished solids from a truncated file.
    # Check every solid boundary and compare its declared facets to the mesh.
    inside_solid = False
    facet_count = 0
    for number, line in enumerate(stream):
        if number % 8192 == 0:
            check_cancel(cancel)
        tokens = line.removeprefix(b"\xef\xbb\xbf").split(maxsplit=1)
        if not tokens:
            continue
        keyword = tokens[0].lower()
        if keyword in (b"solid", b"endsolid"):
            opening = keyword == b"solid"
            if inside_solid == opening:
                raise ConversionError("텍스트 STL의 solid 시작과 끝이 맞지 않습니다.")
            inside_solid = opening
        elif not inside_solid:
            raise ConversionError("텍스트 STL의 solid 블록 밖에 알 수 없는 내용이 있습니다.")
        elif keyword == b"facet":
            facet_count += 1
    if inside_solid:
        raise ConversionError("텍스트 STL 데이터가 끝나기 전에 잘려 있습니다.")

    stream.seek(0)
    check_cancel(cancel)
    try:
        mesh = load_mesh(stream, file_type="stl", process=False)
    except (ValueError, TypeError) as exc:
        raise ConversionError("텍스트 STL의 삼각형 데이터를 읽을 수 없습니다.") from exc
    check_cancel(cancel)
    if not len(mesh.faces):
        raise ConversionError("STL 파일에 읽을 수 있는 삼각형이 없습니다.")
    if len(mesh.faces) != facet_count:
        raise ConversionError("텍스트 STL의 삼각형 데이터가 올바르지 않습니다.")
    return np.asarray(mesh.vertices), np.asarray(mesh.faces)


def load_step(source, cancel=None):
    """Tessellate STEP faces in millimeters, retaining their model placement."""
    check_cancel(cancel)
    try:
        from OCP.BRep import BRep_Tool
        from OCP.BRepMesh import BRepMesh_IncrementalMesh
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.Poly import Poly_MergeNodesTool
        from OCP.Precision import Precision
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TColStd import TColStd_SequenceOfAsciiString
        from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopLoc import TopLoc_Location
        from OCP.TopoDS import TopoDS
    except ImportError as exc:
        raise ConversionError("STEP 형상을 읽는 내장 CAD 라이브러리를 불러오지 못했습니다.") from exc

    try:
        reader = STEPControl_Reader()
        # Python opens the stream so Windows filenames use Unicode paths.
        with source.open("rb") as stream:
            if reader.ReadStream(source.name, stream) != IFSelect_RetDone:
                raise ConversionError("올바른 STEP 파일을 읽을 수 없습니다.")
        check_cancel(cancel)
        length_units, angle_units, solid_angle_units = (TColStd_SequenceOfAsciiString() for _ in range(3))
        reader.FileUnits(length_units, angle_units, solid_angle_units)
        if not length_units.Length():
            raise ConversionError("STEP 파일의 길이 단위 정보를 확인할 수 없습니다.")
        reader.SetSystemLengthUnit(1.0)
        if reader.TransferRoots() <= 0:
            raise ConversionError("STEP 파일에 읽을 수 있는 CAD 형상이 없습니다.")
        shape = reader.OneShape()
        if shape.IsNull():
            raise ConversionError("STEP 파일에 읽을 수 있는 CAD 형상이 없습니다.")
        check_cancel(cancel)

        # Use the same CAD meshing resolution as the suite's STEP importer.
        mesher = BRepMesh_IncrementalMesh(shape, 0.02, False, 0.2, False)
        if not mesher.IsDone():
            raise ConversionError("STEP 표면을 삼각형으로 변환하지 못했습니다.")
        merged = Poly_MergeNodesTool(math.pi, Precision.Confusion_s())
        merged.SetDropDegenerative(True)
        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More():
            check_cancel(cancel)
            face = TopoDS.Face_s(explorer.Current())
            location = TopLoc_Location()
            mesh = BRep_Tool.Triangulation_s(face, location)
            if mesh is None or not mesh.NbTriangles():
                raise ConversionError("STEP 파일에 삼각형으로 변환할 수 없는 면이 있습니다.")
            merged.AddTriangulation(mesh, location.Transformation(), face.Orientation() == TopAbs_REVERSED)
            explorer.Next()
        mesh = merged.Result()
        if mesh is None or not mesh.NbTriangles():
            raise ConversionError("STEP 파일에 표시할 수 있는 표면이 없습니다.")
        vertices = np.array([mesh.Node(i).Coord() for i in range(1, mesh.NbNodes() + 1)], dtype=np.float64)
        check_cancel(cancel)
        faces = np.array([mesh.Triangle(i).Get() for i in range(1, mesh.NbTriangles() + 1)], dtype=np.int32)
        check_cancel(cancel)
        return vertices, faces - 1
    except (RuntimeError, ValueError) as exc:
        raise ConversionError(f"STEP 파일을 처리하지 못했습니다. {exc}") from exc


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

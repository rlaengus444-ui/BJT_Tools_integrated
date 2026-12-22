"""Versioned input keys and controller bindings for the registered tools."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class InputSchema:
    version: int
    variables: dict[str, str] = field(default_factory=dict)
    entries: dict[str, str] = field(default_factory=dict)
    native: bool = False


def _variables(keys):
    # The 1.15 IDs are stable. A controller refactor can change the binding
    # (the value in this mapping) without changing the saved ID.
    return {key: key for key in keys.split()}


INPUT_SCHEMAS = {
    'bjt': InputSchema(1, _variables('''
        mode_var input_var output_var unit_var dpi_x_var dpi_y_var same_dpi_var
        layer_var slice_margin_var batch_var shell_var lattice_width_var spacing_var
        lattice_type_var pattern_var axes_var shell_method_var surface_mode_var crop_xy_var
        crop_z_var crop_margin_var center_var workers_var max_triangles_var save_raw_var
        save_lattice_var intermediate_format_var verify_layer_xor_var print_equivalent_var
        preview_index_var
    ''')),
    'arrange': InputSchema(1, _variables('''
        canvas_width_var canvas_height_var dpi_x_var dpi_y_var stl_layer_height_var
        x_var y_var visible_var opacity_var layer_var layer_scrub_var merge_mode_var
        length_mode_var output_folder_var
    ''')),
    'overlay': InputSchema(1, _variables('''
        output_dir_var match_mode_var overlay_mode_var size_mode_var threshold_var
        material_is_white_var background_value_var material_value_var output_name_mode_var overwrite_var
    ''')),
    'exchanger': InputSchema(1, _variables('''
        a_folder_var b_folder_var a_start_var a_end_var b_start_var b_end_var
    ''')),
    'alignment': InputSchema(1, _variables('vars.dpi vars.switch_layer scan_mode')),
    'thermal': InputSchema(1, _variables('''
        language_var lx ly lz box_k box_density box_cp side_t bottom_t top_t bottom_gap
        floor_emissivity bottom_view_factor top_open_var bed_rho true_rho cp k_solid gas_k
        d10 d50 d90 solid_k_exp contact_blend k_eff hconv emissivity initial_temp
        o2_enabled_var o2_ambient o2_initial o2_d25 o2_temp_exp o2_tau o2_knudsen_var
        o2_top_access_var o2_side_access_var cal_scale cal_h nx ny nz max_dt
        record_interval snapshot_interval
    '''), entries={
        'box_material': 'box_mat',
        'silicon_carbide_type': 'sic_type',
        'conductivity_mode': 'k_mode',
        'oxygen_tortuosity_mode': 'o2_tau_mode',
    }),
    'compare': InputSchema(1, _variables('mode verify_identical filter search')),
    'number_tools': InputSchema(1, _variables('''
        source_var output_var dup_min_var dup_max_var policy_var folder_var ext_var
        scan_min_var scan_max_var
    ''')),
    'sequence_z': InputSchema(1, _variables('''
        initial_z_var feeding_drop_var recoating_rise_var layer_var start_var end_var
    ''')),
    'chitu_checker': InputSchema(1, _variables('gap_var show_all_var')),
    'nesting': InputSchema(1, _variables('''
        profile_var unit_var size_x_var size_y_var size_z_var gap_var wall_var seconds_var
        precision_seconds_var balance_seconds_var seed_var learning_var precision_var native_var
        interlocking_var early_var mode_var balance_var
    ''')),
    'ir_feedback': InputSchema(1, native=True),
    'recoater': InputSchema(1, native=True),
    'vld4': InputSchema(1, native=True),
    'sem': InputSchema(1, native=True),
    'inspection': InputSchema(1, _variables('''
        source_var other_var report_var by_layer_var first_var last_var switch_var dpi_x_var
        dpi_y_var width_var height_var checks.numbers checks.format checks.motion checks.boundary
        checks.compare
    ''')),
}


_THERMAL_LEGACY_PANEL = '!panedwindow/!frame/!canvas/!frame/'
_THERMAL_LEGACY_ENTRIES = {
    _THERMAL_LEGACY_PANEL + '!labelframe2/!canonicalcombobox': 'box_material',
    _THERMAL_LEGACY_PANEL + '!labelframe3/!canonicalcombobox': 'silicon_carbide_type',
    _THERMAL_LEGACY_PANEL + '!labelframe3/!canonicalcombobox2': 'conductivity_mode',
    _THERMAL_LEGACY_PANEL + '!labelframe5/!canonicalcombobox': 'oxygen_tortuosity_mode',
}
_THERMAL_LEGACY_LANGUAGE = '!panedwindow/!frame/!frame/!canonicalcombobox'


def supports_tool_state(key, state):
    schema = INPUT_SCHEMAS.get(key)
    if schema is None or not isinstance(state, dict):
        return True
    version = state.get('schema_version', 0)
    return type(version) is int and 0 <= version <= schema.version


def upgrade_tool_state(key, state):
    schema = INPUT_SCHEMAS.get(key)
    if (schema is None or not isinstance(state, dict) or not state
            or not supports_tool_state(key, state) or state.get('schema_version') == schema.version):
        return state

    upgraded = dict(state, schema_version=schema.version)
    if key == 'thermal' and isinstance(state.get('entries'), dict):
        entries = state['entries'].copy()
        for path, name in _THERMAL_LEGACY_ENTRIES.items():
            if path in entries:
                entries.setdefault(name, entries.pop(path))
        # The language chooser already has a canonical model variable.
        language = entries.pop(_THERMAL_LEGACY_LANGUAGE, None)
        variables = state.get('variables', {})
        if language in ('ko', 'en') and isinstance(variables, dict) and 'language_var' not in variables:
            upgraded['variables'] = dict(variables, language_var=language)
        if entries:
            upgraded['entries'] = entries
        else:
            upgraded.pop('entries')
    return upgraded

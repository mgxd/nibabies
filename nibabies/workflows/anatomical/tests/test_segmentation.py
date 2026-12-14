import pytest

from nibabies.workflows.anatomical.segmentation import init_segmentation_wf


@pytest.fixture
def jlf_atlases(tmp_path):
    atlas_dir = tmp_path / 'atlases'
    for sub in ('01', '02'):
        sub_dir = atlas_dir / f'sub-{sub}'
        sub_dir.mkdir(parents=True)
        (sub_dir / f'sub-{sub}_desc-aseg_dseg.nii.gz').touch()
        (sub_dir / f'sub-{sub}_T2w.nii.gz').touch()
    return atlas_dir


def test_jlf_segmentation_wf(jlf_atlases):
    wf = init_segmentation_wf(sloppy=True, method='jlf', jlf_template_dir=jlf_atlases)

    jlf_wf = wf.get_node('jlf_wf')
    apply_template = jlf_wf.get_node('apply_template')
    assert sorted(apply_template.inputs.input_image) == sorted(
        str(p) for p in jlf_atlases.glob('sub-*/*_T2w.nii.gz')
    )

    graph = wf._create_flat_graph()
    names = {node.fullname.split('.')[-1] for node in graph.nodes}
    assert {'norm_templates', 'apply_template', 'apply_seg', 'jointfusion'} <= names


@pytest.mark.parametrize(('image_type', 'fast_type'), [('T1w', 1), ('T2w', 2)])
def test_fast_image_type(image_type, fast_type):
    wf = init_segmentation_wf(sloppy=True, method='fast', image_type=image_type)

    fast = wf.get_node('fast')
    assert fast.inputs.img_type == fast_type


@pytest.mark.parametrize(
    ('image_type', 'age_months', 'classes', 'lut'),
    [
        ('T2w', 3, 4, (0, 3, 2, 1, 2)),
        ('T2w', 7, 3, (0, 3, 1, 2)),
        ('T2w', 12, 3, (0, 3, 1, 2)),
        ('T1w', 3, 3, (0, 3, 1, 2)),
    ],
)
def test_fast_classes_by_age(image_type, age_months, classes, lut):
    wf = init_segmentation_wf(
        sloppy=True, method='fast', image_type=image_type, age_months=age_months
    )

    assert wf.get_node('fast').inputs.number_classes == classes
    assert wf.get_node('to_dseg').inputs.lut == lut


def test_fast_infantile_merges_wm():
    wf = init_segmentation_wf(sloppy=True, method='fast', image_type='T2w', age_months=3)

    merge_wm = wf.get_node('merge_wm')
    fast2bids = wf.get_node('fast2bids')
    assert wf._graph.get_edge_data(merge_wm, fast2bids)['connect'] == [('out_file', 'in2')]


def test_jlf_requires_atlases():
    with pytest.raises(RuntimeError, match='template directory'):
        init_segmentation_wf(sloppy=True, method='jlf')

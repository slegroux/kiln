"""PipelineCache: lazy builds, pinned templates, and release by owner, kind or target."""

from types import SimpleNamespace

from kiln.graphics.pipeline_cache import PipelineCache, next_owner_key


class FakeContext:
    def __init__(self):
        self.released = []

    def release(self, obj):
        self.released.append(obj)


class Owner:
    def __init__(self):
        self._key = next_owner_key()


def make_cache():
    ctx = FakeContext()
    cache = PipelineCache(ctx)
    built = []

    def build(blend, target, texture, shader, template):
        pipeline = SimpleNamespace(
            uniforms=None, args=(blend, target, texture, shader), template=template
        )
        built.append(pipeline)
        return pipeline

    cache.register(1, build)
    cache.register(2, build)
    return cache, ctx, built


def test_each_key_is_built_once_and_reused():
    cache, _, built = make_cache()
    first = cache.get(1, "alpha")
    for _ in range(100):
        assert cache.get(1, "alpha") is first
    # The program's template, then the pipeline built from it.
    assert len(built) == 2 and cache.builds == 1 and cache.source_builds == 1
    assert len(cache) == 1
    assert first == (built[1], None)
    assert built[0].args == (None, None, None, None) and built[0].template is None


def test_every_build_of_a_program_uses_its_pinned_template():
    cache, _, built = make_cache()
    tex_a, tex_b = Owner(), Owner()
    cache.get(1, "alpha", texture=tex_a)
    cache.get(1, "add", texture=tex_a)
    cache.get(1, "alpha", texture=tex_b)
    cache.get(2, "alpha")  # another kind: another program, another template
    template_1, template_2 = built[0], built[4]
    assert template_1.template is None and template_2.template is None
    assert all(p.template is template_1 for p in built[1:4])
    assert built[5].template is template_2
    assert built[3].args == ("alpha", None, tex_b, None)
    assert cache.source_builds == 2 and cache.builds == 4


def test_releasing_every_owner_keeps_the_template_so_nothing_recompiles():
    cache, ctx, built = make_cache()
    tex_a, tex_b = Owner(), Owner()
    cache.get(1, "alpha", texture=tex_a)
    cache.get(1, "alpha", texture=tex_b)
    cache.get(2, "alpha")
    cache.release_owner(tex_a)
    assert ctx.released == [built[1]]
    assert len(cache) == 2
    cache.release_owner(tex_b)
    for _ in range(50):  # a texture created and released every frame
        owner = Owner()
        cache.get(1, "alpha", texture=owner)
        cache.release_owner(owner)
    assert cache.source_builds == 2
    assert all(p.template is built[0] for p in built[5:])
    assert built[0] not in ctx.released


def test_releasing_a_shader_owner_drops_its_template():
    cache, ctx, built = make_cache()
    shader = Owner()
    cache.get(1, "alpha", shader=shader)
    cache.release_owner(shader)
    assert ctx.released == [built[1], built[0]]
    cache.get(1, "alpha", shader=shader)
    assert cache.source_builds == 2


def test_the_cache_never_keeps_its_owners_alive():
    import gc
    import weakref

    cache, _, _ = make_cache()
    # Like the renderer's builders, this one keeps nothing of its owners.
    cache.register(3, lambda *args: SimpleNamespace(uniforms=None))
    owner = Owner()
    cache.get(3, "alpha", texture=owner)
    ref = weakref.ref(owner)
    del owner
    gc.collect()
    assert ref() is None


def test_release_where_and_clear():
    cache, ctx, _ = make_cache()
    target = Owner()
    cache.get(1, "alpha")
    cache.get(2, "alpha")
    cache.get(2, "alpha", target=target)
    cache.release_where(lambda key: key[0] == 2 and key[2] is None)
    assert sorted(k[0] for k in cache.keys()) == [1, 2]
    assert len(ctx.released) == 1  # the templates stay
    cache.clear()
    assert len(cache) == 0 and len(ctx.released) == 5  # 3 pipelines and 2 templates


def test_a_finaliser_releasing_during_release_where_does_not_break_it():
    cache, _, _ = make_cache()
    owners = [Owner() for _ in range(3)]
    for owner in owners:
        cache.get(1, "alpha", texture=owner)

    def predicate(key):
        cache.release_owner(owners[2])  # as a Texture's __del__ might, mid-scan
        return key[3] == owners[0]._key

    cache.release_where(predicate)
    assert [k[3] for k in cache.keys()] == [owners[1]._key]

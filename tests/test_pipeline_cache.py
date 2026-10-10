"""PipelineCache: lazy builds, templates, and release by owner, kind or target."""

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
    assert len(built) == 1 and cache.builds == 1 and len(cache) == 1
    assert first == (built[0], None)


def test_later_builds_of_a_program_use_the_first_as_template():
    cache, _, built = make_cache()
    tex_a, tex_b = Owner(), Owner()
    cache.get(1, "alpha", texture=tex_a)
    cache.get(1, "add", texture=tex_a)
    cache.get(1, "alpha", texture=tex_b)
    cache.get(2, "alpha")  # another kind: another program
    assert built[0].template is None
    assert built[1].template is built[0] and built[2].template is built[0]
    assert built[3].template is None
    assert built[2].args == ("alpha", None, tex_b, None)


def test_releasing_an_owner_frees_only_its_pipelines_and_promotes_a_template():
    cache, ctx, built = make_cache()
    tex_a, tex_b = Owner(), Owner()
    cache.get(1, "alpha", texture=tex_a)
    cache.get(1, "alpha", texture=tex_b)
    cache.get(2, "alpha")
    cache.release_owner(tex_a)
    assert ctx.released == [built[0]]
    assert len(cache) == 2
    cache.get(1, "add", texture=tex_b)
    assert built[3].template is built[1]  # tex_b's pipeline is now the template
    cache.release_owner(tex_b)
    cache.get(1, "alpha", texture=Owner())
    assert built[4].template is None  # no live pipeline of that program left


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
    cache.clear()
    assert len(cache) == 0 and len(ctx.released) == 3

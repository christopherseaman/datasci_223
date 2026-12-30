const assert = require("node:assert/strict");
const test = require("node:test");
const Review = require("../lecture-review.11ty.js");

test("the unlisted review index links to each lecture's materials and comic previews", () => {
  const template = new Review();
  const { reviews, eleventyExcludeFromCollections } = template.data();
  assert.equal(eleventyExcludeFromCollections, true);
  const index = template.render({ review: reviews[0] });

  for (const review of reviews.slice(1)) {
    const page = template.render({ review });
    const { id } = review;
    assert.ok(index.includes(`href="./${id}/"`), id);
    assert.ok(page.includes(`href="../../${id}/"`), id);
    assert.ok(page.includes("<img "), id);
    for (const section of ["materials", "comic-previews"]) {
      assert.ok(index.includes(`href="./${id}/#${section}"`), id);
      assert.ok(page.includes(`id="${section}"`), id);
    }
    for (const [, link] of index.matchAll(/href="\.\/(\d{2}\/#.*?)"/g)) {
      const [folder, anchor] = link.split("/#");
      if (folder === id) assert.ok(page.includes(`id="${anchor}"`), link);
    }
  }
});

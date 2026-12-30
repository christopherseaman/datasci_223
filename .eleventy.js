const fs = require("node:fs");
const path = require("node:path").posix;
const syntaxHighlight = require("@11ty/eleventy-plugin-syntaxhighlight");
const markdownIt = require("markdown-it");
const markdownItTaskLists = require("markdown-it-task-lists");
const markdownItCallouts = require("markdown-it-obsidian-callouts");

function lectureResourceUrl(url, data) {
  const page = data.page;
  if (!url || !page?.inputPath?.match(/^\.\/\d{2}\//) || !page.url || /^(?:[a-z][a-z0-9+.-]*:|[\/#?])/i.test(url)) {
    return url;
  }
  const [, pathname, suffix] = url.match(/^([^?#]+)(.*)$/);
  const resource = path.join(path.dirname(page.inputPath), decodeURIComponent(pathname));
  const renderedDirectory = page.url.endsWith("/") ? page.url : path.dirname(page.url);
  if (/^\d{2}\/media\//.test(resource) && fs.existsSync(resource)) {
    return path.relative(renderedDirectory, "/" + resource).split("/").map(encodeURIComponent).join("/") + suffix;
  }
  if (/^\d{2}\/(demo|assignment)\//.test(resource) && fs.existsSync(resource)) {
    const encoded = resource.split("/").map(encodeURIComponent).join("/");
    return "https://github.com/christopherseaman/datasci_223/blob/main/" + encoded + suffix;
  }
  if (/^\d{2}\/BONUS\.md$/.test(resource) && fs.existsSync(resource)) {
    return path.relative(renderedDirectory, "/" + resource.slice(0, -3)) + "/" + suffix;
  }
  return url;
}

module.exports = function (eleventyConfig) {
  eleventyConfig.addPlugin(syntaxHighlight);

  const md = markdownIt({ html: true, linkify: true, typographer: true })
    .use(markdownItTaskLists)
    .use(markdownItCallouts);
  // Lesson resources use paths relative to the Markdown source, including nested BONUS pages.
  for (const [rule, attribute] of [["link_open", "href"], ["image", "src"]]) {
    const render = md.renderer.rules[rule];
    md.renderer.rules[rule] = (tokens, index, options, data, renderer) => {
      const token = tokens[index];
      token.attrSet(attribute, lectureResourceUrl(token.attrGet(attribute), data));
      return render ? render(tokens, index, options, data, renderer) : renderer.renderToken(tokens, index, options);
    };
  }
  eleventyConfig.setLibrary("md", md);
  eleventyConfig.addPassthroughCopy({ "refs/lecture_review/media": "lecture-review/media" });

  // Passthrough copy — lecture media
  // Copy XX/media/ → XX/media/ so relative paths work from /XX/
  for (const id of ["01","02","03","04","05","06","07","08","09","10","11"]) {
    eleventyConfig.addPassthroughCopy({
      [`${id}/media`]: `${id}/media`,
    });
  }

  // Computed data — layout, title, and permalink from file paths
  eleventyConfig.addGlobalData("eleventyComputed", {
    layout: (data) => data.layout || "layout.njk",
    title: (data) => {
      if (data.title) return data.title;
      const inputPath = data.page?.inputPath || "";
      const match = inputPath.match(/(\d{2})\/lecture_\d{2}\.md$/);
      if (!match) return undefined;
      const nav = require("./_data/nav.js");
      const lecture = nav.lectures.find((l) => l.id === match[1]);
      return lecture ? `${match[1]}: ${lecture.label}` : undefined;
    },
    permalink: (data) => {
      if (data.permalink) return data.permalink;
      const inputPath = data.page?.inputPath || "";
      const lectureMatch = inputPath.match(/(\d{2})\/lecture_\d{2}\.md$/);
      if (lectureMatch) return `/${lectureMatch[1]}/`;
      return undefined;
    },
  });

  // Lecture collection for index page listing
  eleventyConfig.addCollection("lectures", (collectionApi) => {
    return collectionApi
      .getFilteredByGlob("*/lecture_*.md")
      .sort((a, b) => {
        const numA = a.inputPath.match(/(\d{2})\/lecture_\d{2}\.md$/)?.[1] || "0";
        const numB = b.inputPath.match(/(\d{2})\/lecture_\d{2}\.md$/)?.[1] || "0";
        return numA.localeCompare(numB);
      });
  });

  eleventyConfig.addWatchTarget("_includes/");

  return {
    dir: { input: ".", output: "_site", includes: "_includes", data: "_data" },
    markdownTemplateEngine: "njk",
    pathPrefix: process.env.ELEVENTY_PATH_PREFIX || "/",
  };
};

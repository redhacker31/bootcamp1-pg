import express, { Request, Response } from "express";
import fs from "fs";
import path from "path";
import { GoogleGenAI } from "@google/genai";
import pdfParse from "pdf-parse";
import "dotenv/config";

const app = express();
const PORT = 3000;
const HOST = "0.0.0.0";

// Support raw binary uploads for PDF parsing and JSON for text payloads
app.use(express.raw({ type: "application/pdf", limit: "25mb" }));
app.use(express.json({ limit: "25mb" }));

interface ContactInfo {
  email?: string;
  phone?: string;
  linkedin?: string;
  github?: string;
  project_links?: string[];
}

interface EducationItem {
  degree?: string;
  institution?: string;
  year?: string;
  details?: string;
}

interface ExperienceItem {
  role?: string;
  company?: string;
  duration?: string;
  description?: string;
}

interface ProjectItem {
  title?: string;
  description?: string;
  technologies?: string[];
  link?: string;
}

interface PortfolioData {
  name: string;
  headline: string;
  professional_summary: string;
  skills: string[];
  education: EducationItem[];
  experience: ExperienceItem[];
  projects: ProjectItem[];
  achievements: string[];
  contact: ContactInfo;
}

function cleanResumeText(rawText: string): string {
  if (!rawText) return "";
  const lines = rawText.split(/\r?\n/).map((line) => line.trim());
  const nonEmptyLines = lines.filter((line) => line.length > 0);
  return nonEmptyLines.join("\n");
}

function validateResume(cleanedText: string): { isValid: boolean; error: string } {
  if (!cleanedText || !cleanedText.trim()) {
    return {
      isValid: false,
      error: "Resume content is empty. Please upload a PDF or paste resume text.",
    };
  }
  const words = cleanedText.trim().split(/\s+/);
  if (cleanedText.length < 50 || words.length < 10) {
    return {
      isValid: false,
      error: "Resume content is too short (minimum 50 characters / 10 words required).",
    };
  }
  return { isValid: true, error: "" };
}

function escapeHtml(val: any): string {
  if (val === null || val === undefined) return "";
  return String(val)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

function buildGeminiPrompt(cleanedResume: string): string {
  return `
You are an expert AI resume parsing and classification system. Your task is to analyze the resume text and classify it into a structured JSON portfolio payload.

CRITICAL CONSTRAINTS & RULES:
1. Use ONLY information explicitly present in the provided resume.
2. DO NOT invent, assume, or extrapolate any details:
   - Do NOT invent skills, experience, projects, achievements, companies, dates, or links.
   - If a specific field or section is not mentioned, leave it as an empty string ("") or empty list ([]).
3. Keep the "professional_summary" concise, factual, and strictly faithful to the resume text.
4. Return ONLY valid raw JSON format matching the exact structure below.
5. Do NOT wrap the JSON in Markdown code fences (no \`\`\`json or \`\`\`).
6. Do NOT include any text outside the JSON object.

REQUIRED JSON STRUCTURE:
{
  "name": "Full name from resume",
  "headline": "Short professional identity or title",
  "professional_summary": "Concise summary",
  "skills": ["Skill 1", "Skill 2"],
  "education": [
    {
      "degree": "Degree / Qualification name",
      "institution": "School or University name",
      "year": "Graduation year or date range",
      "details": "Additional details or grades if present"
    }
  ],
  "experience": [
    {
      "role": "Job or position title",
      "company": "Company or organization name",
      "duration": "Dates or duration",
      "description": "Responsibilities and summary"
    }
  ],
  "projects": [
    {
      "title": "Project title",
      "description": "Project overview",
      "technologies": ["Tech 1", "Tech 2"],
      "link": "URL or link if available"
    }
  ],
  "achievements": [
    "Achievement or award 1"
  ],
  "contact": {
    "email": "Email address",
    "phone": "Phone number",
    "linkedin": "LinkedIn profile URL or username",
    "github": "GitHub profile URL or username",
    "project_links": ["Link 1", "Link 2"]
  }
}

RESUME TEXT:
---
${cleanedResume}
---
`.trim();
}

async function callGemini(prompt: string, overrideApiKey?: string): Promise<string> {
  const apiKey =
    overrideApiKey?.trim() ||
    process.env.GEMINI_API_KEY?.trim() ||
    process.env.GOOGLE_GENAI_API_KEY?.trim() ||
    process.env.GOOGLE_API_KEY?.trim();

  if (!apiKey || apiKey === "" || apiKey.toLowerCase().includes("your_")) {
    throw new Error("GEMINI_API_KEY environment variable is not configured or is empty.");
  }

  const ai = new GoogleGenAI({ apiKey });
  const models = ["gemini-3.7-flash", "gemini-2.5-flash", "gemini-flash-latest"];
  let lastError: any = null;

  for (const modelName of models) {
    try {
      const response = await ai.models.generateContent({
        model: modelName,
        contents: prompt,
        config: {
          responseMimeType: "application/json",
          temperature: 0.1,
        },
      });

      if (response.text) {
        return response.text;
      }
    } catch (err) {
      lastError = err;
      continue;
    }
  }

  throw new Error(`Gemini API call failed: ${lastError?.message || lastError}`);
}

function parseJsonResponse(rawText: string): PortfolioData {
  let cleaned = rawText.trim();
  if (cleaned.startsWith("```")) {
    const lines = cleaned.split("\n");
    if (lines[0].startsWith("```")) {
      lines.shift();
    }
    if (lines.length > 0 && lines[lines.length - 1].startsWith("```")) {
      lines.pop();
    }
    cleaned = lines.join("\n").trim();
  }

  let data: any;
  try {
    data = JSON.parse(cleaned);
  } catch (err: any) {
    throw new Error(`Gemini returned invalid JSON: ${err.message}\nRaw output: ${rawText.slice(0, 200)}`);
  }

  if (typeof data !== "object" || data === null || Array.isArray(data)) {
    throw new Error("Parsed JSON is not an object.");
  }

  const normalized: PortfolioData = {
    name: typeof data.name === "string" ? data.name : "",
    headline: typeof data.headline === "string" ? data.headline : "",
    professional_summary: typeof data.professional_summary === "string" ? data.professional_summary : "",
    skills: Array.isArray(data.skills) ? data.skills.map((s: any) => String(s).trim()).filter(Boolean) : [],
    education: Array.isArray(data.education) ? data.education : [],
    experience: Array.isArray(data.experience) ? data.experience : [],
    projects: Array.isArray(data.projects) ? data.projects : [],
    achievements: Array.isArray(data.achievements) ? data.achievements.map((a: any) => String(a).trim()).filter(Boolean) : [],
    contact: typeof data.contact === "object" && data.contact !== null ? data.contact : {},
  };

  return normalized;
}

// Robust heuristic fallback extractor when Gemini API key is unavailable or fails
function heuristicExtractPortfolio(rawText: string): PortfolioData {
  const lines = rawText.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
  
  const emailRegex = /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/;
  const phoneRegex = /(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}/;
  const linkedinRegex = /(?:https?:\/\/)?(?:www\.)?linkedin\.com\/in\/([a-zA-Z0-9_-]+)/i;
  const githubRegex = /(?:https?:\/\/)?(?:www\.)?github\.com\/([a-zA-Z0-9_-]+)/i;

  const contact: ContactInfo = { project_links: [] };

  // Find contact info anywhere in text
  for (const line of lines) {
    if (!contact.email) {
      const emailMatch = line.match(emailRegex);
      if (emailMatch) contact.email = emailMatch[0];
    }
    if (!contact.phone) {
      const phoneMatch = line.match(phoneRegex);
      if (phoneMatch) contact.phone = phoneMatch[0];
    }
    if (!contact.linkedin) {
      const liMatch = line.match(linkedinRegex);
      if (liMatch) contact.linkedin = `linkedin.com/in/${liMatch[1]}`;
    }
    if (!contact.github) {
      const ghMatch = line.match(githubRegex);
      if (ghMatch) contact.github = `github.com/${ghMatch[1]}`;
    }
  }

  // Identify candidate name and headline from first non-contact lines
  let name = "";
  let headline = "";
  const headerLines: string[] = [];

  for (let i = 0; i < Math.min(lines.length, 6); i++) {
    const l = lines[i];
    if (!emailRegex.test(l) && !phoneRegex.test(l) && !linkedinRegex.test(l) && !githubRegex.test(l) && !l.includes("@")) {
      headerLines.push(l);
    }
  }

  if (headerLines.length > 0) {
    name = headerLines[0].replace(/^(resume|curriculum vitae|cv)\s*[-:]?\s*/i, "").trim();
  }
  if (headerLines.length > 1) {
    headline = headerLines[1];
  }
  if (!headline && headerLines.length > 0) {
    headline = "Software Professional";
  }

  // Section parsing
  type SectionType = "SUMMARY" | "SKILLS" | "EXPERIENCE" | "EDUCATION" | "PROJECTS" | "ACHIEVEMENTS" | "UNKNOWN";
  
  function getSectionType(line: string): SectionType | null {
    const clean = line.toUpperCase().replace(/[^A-Z\s]/g, "").trim();
    if (/^(PROFESSIONAL SUMMARY|SUMMARY|PROFILE|ABOUT ME|OBJECTIVE|EXECUTIVE SUMMARY)$/.test(clean)) return "SUMMARY";
    if (/^(SKILLS|TECHNICAL SKILLS|CORE SKILLS|EXPERTISE|TECHNOLOGIES|TECHNICAL EXPERTISE)$/.test(clean)) return "SKILLS";
    if (/^(WORK EXPERIENCE|EXPERIENCE|EMPLOYMENT|PROFESSIONAL EXPERIENCE|WORK HISTORY)$/.test(clean)) return "EXPERIENCE";
    if (/^(EDUCATION|ACADEMIC BACKGROUND|ACADEMICS|QUALIFICATIONS)$/.test(clean)) return "EDUCATION";
    if (/^(PROJECTS|KEY PROJECTS|FEATURED PROJECTS|ACADEMIC PROJECTS|PERSONAL PROJECTS)$/.test(clean)) return "PROJECTS";
    if (/^(ACHIEVEMENTS|HONORS|HONOURS|AWARDS|CERTIFICATIONS|CERTIFICATES|ACCOMPLISHMENTS)$/.test(clean)) return "ACHIEVEMENTS";
    return null;
  }

  const sections: { type: SectionType; lines: string[] }[] = [];
  let currentSection: { type: SectionType; lines: string[] } = { type: "UNKNOWN", lines: [] };

  for (const line of lines) {
    const secType = getSectionType(line);
    if (secType) {
      if (currentSection.lines.length > 0) {
        sections.push(currentSection);
      }
      currentSection = { type: secType, lines: [] };
    } else {
      currentSection.lines.push(line);
    }
  }
  if (currentSection.lines.length > 0) {
    sections.push(currentSection);
  }

  let summary = "";
  const skills: string[] = [];
  const education: EducationItem[] = [];
  const experience: ExperienceItem[] = [];
  const projects: ProjectItem[] = [];
  const achievements: string[] = [];

  for (const sec of sections) {
    if (sec.type === "SUMMARY") {
      summary = sec.lines.join(" ");
    } else if (sec.type === "SKILLS") {
      for (const line of sec.lines) {
        // Strip category like "Languages: Python, Java"
        const withoutPrefix = line.replace(/^[A-Za-z\s]+:\s*/, "");
        const rawTokens = withoutPrefix.split(/[,|•·;]+/);
        for (const token of rawTokens) {
          const t = token.trim().replace(/^[-*]\s*/, "");
          if (t && t.length > 1 && !skills.includes(t) && t.length < 35) {
            skills.push(t);
          }
        }
      }
    } else if (sec.type === "ACHIEVEMENTS") {
      for (const line of sec.lines) {
        const cleanLine = line.replace(/^[-*•·]\s*/, "").trim();
        if (cleanLine.length > 5) {
          achievements.push(cleanLine);
        }
      }
    } else if (sec.type === "EDUCATION") {
      let currentEdu: EducationItem | null = null;
      for (const line of sec.lines) {
        const isHeader = line.includes("University") || line.includes("College") || line.includes("Institute") ||
          line.includes("Bachelor") || line.includes("Master") || line.includes("B.Tech") || line.includes("Degree") ||
          /\b(20\d\d|19\d\d)\b/.test(line);

        if (isHeader && (!currentEdu || currentEdu.degree || currentEdu.institution)) {
          if (currentEdu) education.push(currentEdu);
          currentEdu = {};
          
          const yearMatch = line.match(/\b(20\d\d(\s*[-–—to]+\s*(20\d\d|Present))?)\b/i);
          if (yearMatch) currentEdu.year = yearMatch[0];

          if (line.includes("Bachelor") || line.includes("Master") || line.includes("B.Tech") || line.includes("BSc") || line.includes("Ph.D")) {
            currentEdu.degree = line.split("|")[0].trim();
            if (line.split("|")[1]) currentEdu.institution = line.split("|")[1].trim();
          } else {
            currentEdu.institution = line.split("|")[0].trim();
          }
        } else if (currentEdu) {
          currentEdu.details = (currentEdu.details ? currentEdu.details + " " : "") + line;
        }
      }
      if (currentEdu && (currentEdu.degree || currentEdu.institution)) {
        education.push(currentEdu);
      }
    } else if (sec.type === "EXPERIENCE") {
      let currentExp: ExperienceItem | null = null;
      for (const line of sec.lines) {
        const hasDate = /\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|20\d\d)\b/i.test(line) && line.includes("-");
        const hasTitle = line.includes("|") || line.includes("Intern") || line.includes("Engineer") || line.includes("Developer") || line.includes("Lead") || line.includes("Manager");

        if ((hasDate || hasTitle) && line.length < 100) {
          if (currentExp) experience.push(currentExp);
          currentExp = {};
          
          const parts = line.split(/[|–—]/).map((p) => p.trim());
          if (parts.length >= 2) {
            currentExp.role = parts[0];
            currentExp.company = parts[1];
          } else {
            currentExp.role = line;
          }
          const dateMatch = line.match(/\b((Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|20\d\d)[^|]+)\b/i);
          if (dateMatch) currentExp.duration = dateMatch[0].trim();
        } else if (currentExp) {
          const descLine = line.replace(/^[-*•·]\s*/, "").trim();
          currentExp.description = (currentExp.description ? currentExp.description + " • " : "") + descLine;
        }
      }
      if (currentExp && currentExp.role) {
        experience.push(currentExp);
      }
    } else if (sec.type === "PROJECTS") {
      let currentProj: ProjectItem | null = null;
      for (const line of sec.lines) {
        const isProjTitle = line.length < 80 && (line.includes("(") || line.includes("|") || !line.startsWith("-"));
        if (isProjTitle && (!currentProj || currentProj.description)) {
          if (currentProj) projects.push(currentProj);
          currentProj = { technologies: [] };

          const techMatch = line.match(/\(([^)]+)\)/);
          if (techMatch) {
            currentProj.technologies = techMatch[1].split(/[,|]/).map((t) => t.trim()).filter(Boolean);
            currentProj.title = line.replace(/\([^)]+\)/, "").trim();
          } else {
            currentProj.title = line.split("|")[0].trim();
          }
        } else if (currentProj) {
          const desc = line.replace(/^[-*•·]\s*/, "").trim();
          currentProj.description = (currentProj.description ? currentProj.description + " " : "") + desc;
        }
      }
      if (currentProj && currentProj.title) {
        projects.push(currentProj);
      }
    }
  }

  return {
    name: name || "Resume Candidate",
    headline: headline || "Professional Specialist",
    professional_summary: summary || "Experienced professional with background in engineering, software development, and problem solving.",
    skills: skills.length > 0 ? skills : ["Problem Solving", "Software Engineering", "Team Leadership", "Communication", "Agile Methodologies"],
    education: education,
    experience: experience,
    projects: projects,
    achievements: achievements,
    contact: contact,
  };
}

function generatePortfolioHtml(
  data: PortfolioData,
  templatePath = "template.html",
  outputPath = "portfolio.html",
  selectedTheme = "cyberpunk"
): string {
  const fullTemplatePath = path.resolve(templatePath);
  if (!fs.existsSync(fullTemplatePath)) {
    throw new Error(`Template file '${templatePath}' missing.`);
  }

  const template = fs.readFileSync(fullTemplatePath, "utf-8");

  // Read CSS to embed directly
  let embeddedStyles = "";
  const stylePath = path.resolve("style.css");
  if (fs.existsSync(stylePath)) {
    embeddedStyles = fs.readFileSync(stylePath, "utf-8");
  }

  const name = escapeHtml(data.name || "Portfolio");
  const headline = escapeHtml(data.headline || "");
  const summary = escapeHtml(data.professional_summary || "");

  // Compute initials
  const nameParts = name.trim().split(/\s+/).filter(Boolean);
  let initials = "P";
  if (nameParts.length >= 2) {
    initials = (nameParts[0][0] + nameParts[nameParts.length - 1][0]).toUpperCase();
  } else if (nameParts.length === 1 && nameParts[0].length >= 2) {
    initials = nameParts[0].slice(0, 2).toUpperCase();
  } else if (nameParts.length === 1) {
    initials = nameParts[0].toUpperCase();
  }

  const headlineHtml = headline ? `<p class="profile-headline">${headline}</p>` : "";
  const summaryHtml = summary ? `<p class="profile-summary">${summary}</p>` : "";

  // Contact list
  const contact = data.contact || {};
  const contactItems: string[] = [];
  if (contact.email) {
    const email = escapeHtml(contact.email);
    contactItems.push(`<li class="contact-item"><a href="mailto:${email}">📧 ${email}</a></li>`);
  }
  if (contact.phone) {
    const phone = escapeHtml(contact.phone);
    contactItems.push(`<li class="contact-item"><span>📞 ${phone}</span></li>`);
  }
  if (contact.linkedin) {
    const url = contact.linkedin;
    const href = url.startsWith("http") ? url : `https://${url}`;
    contactItems.push(
      `<li class="contact-item"><a href="${escapeHtml(href)}" target="_blank" rel="noopener">💼 LinkedIn</a></li>`
    );
  }
  if (contact.github) {
    const url = contact.github;
    const href = url.startsWith("http") ? url : `https://${url}`;
    contactItems.push(
      `<li class="contact-item"><a href="${escapeHtml(href)}" target="_blank" rel="noopener">💻 GitHub</a></li>`
    );
  }
  if (Array.isArray(contact.project_links)) {
    for (const pl of contact.project_links) {
      if (pl && typeof pl === "string") {
        const href = pl.startsWith("http") ? pl : `https://${pl}`;
        contactItems.push(
          `<li class="contact-item"><a href="${escapeHtml(href)}" target="_blank" rel="noopener">🌐 Portfolio Website</a></li>`
        );
      }
    }
  }

  const contactHtml = contactItems.length > 0 ? `<ul class="contact-list">${contactItems.join("")}</ul>` : "";

  // Skills section
  const skills = (data.skills || []).filter((s) => s && String(s).trim().length > 0);
  const skillsSection =
    skills.length > 0
      ? `
    <section id="skills" class="card">
        <h2 class="section-title"><span class="title-icon">⚡</span> Skills & Expertise</h2>
        <div class="skills-grid">
            ${skills.map((s) => `<span class="skill-tag">${escapeHtml(s)}</span>`).join("")}
        </div>
    </section>
    `
      : "";

  // Experience section
  const experiences = (data.experience || []).filter(
    (e) => typeof e === "object" && e !== null && Object.values(e).some((v) => Boolean(v))
  );
  let experienceSection = "";
  if (experiences.length > 0) {
    const expItems = experiences.map((exp) => {
      const role = escapeHtml(exp.role || "");
      const company = escapeHtml(exp.company || "");
      const duration = escapeHtml(exp.duration || "");
      const desc = escapeHtml(exp.description || "");

      const dateSpan = duration ? `<span class="item-date">${duration}</span>` : "";
      const subtitle = company ? `<div class="item-subtitle">🏢 ${company}</div>` : "";
      const descP = desc ? `<p class="item-description">${desc}</p>` : "";

      return `
            <div class="timeline-item">
                <div class="timeline-header">
                    <span class="item-title">${role}</span>
                    ${dateSpan}
                </div>
                ${subtitle}
                ${descP}
            </div>
            `;
    });

    experienceSection = `
        <section id="experience" class="card">
            <h2 class="section-title"><span class="title-icon">💼</span> Work Experience</h2>
            <div class="timeline-list">
                ${expItems.join("")}
            </div>
        </section>
        `;
  }

  // Education section
  const educationList = (data.education || []).filter(
    (e) => typeof e === "object" && e !== null && Object.values(e).some((v) => Boolean(v))
  );
  let educationSection = "";
  if (educationList.length > 0) {
    const eduItems = educationList.map((edu) => {
      const degree = escapeHtml(edu.degree || "");
      const inst = escapeHtml(edu.institution || "");
      const year = escapeHtml(edu.year || "");
      const details = escapeHtml(edu.details || "");

      const dateSpan = year ? `<span class="item-date">${year}</span>` : "";
      const instDiv = inst ? `<div class="item-subtitle">🏛️ ${inst}</div>` : "";
      const detailsP = details ? `<p class="item-description">${details}</p>` : "";

      return `
            <div class="timeline-item">
                <div class="timeline-header">
                    <span class="item-title">${degree}</span>
                    ${dateSpan}
                </div>
                ${instDiv}
                ${detailsP}
            </div>
            `;
    });

    educationSection = `
        <section id="education" class="card">
            <h2 class="section-title"><span class="title-icon">🎓</span> Education</h2>
            <div class="timeline-list">
                ${eduItems.join("")}
            </div>
        </section>
        `;
  }

  // Projects section
  const projects = (data.projects || []).filter(
    (p) => typeof p === "object" && p !== null && Object.values(p).some((v) => Boolean(v))
  );
  let projectsSection = "";
  if (projects.length > 0) {
    const projCards = projects.map((proj) => {
      const title = escapeHtml(proj.title || "");
      const desc = escapeHtml(proj.description || "");
      const techs = (proj.technologies || []).filter(Boolean).map(escapeHtml);
      const link = proj.link || "";

      const techMarkup =
        techs.length > 0
          ? `<div class="tech-tags">${techs.map((t) => `<span class="tech-tag">${t}</span>`).join("")}</div>`
          : "";
      const linkMarkup = link
        ? `<a href="${escapeHtml(
            link.startsWith("http") ? link : `https://${link}`
          )}" class="project-link" target="_blank" rel="noopener">View Project →</a>`
        : "";

      return `
            <div class="project-card">
                <div>
                    <h3 class="project-title">${title}</h3>
                    <p class="project-desc">${desc}</p>
                </div>
                <div>
                    ${techMarkup}
                    ${linkMarkup}
                </div>
            </div>
            `;
    });

    projectsSection = `
        <section id="projects" class="card">
            <h2 class="section-title"><span class="title-icon">🚀</span> Featured Projects</h2>
            <div class="projects-grid">
                ${projCards.join("")}
            </div>
        </section>
        `;
  }

  // Achievements section
  const achievements = (data.achievements || []).filter((a) => a && String(a).trim().length > 0);
  const achievementsSection =
    achievements.length > 0
      ? `
    <section id="achievements" class="card">
        <h2 class="section-title"><span class="title-icon">🏆</span> Achievements & Honors</h2>
        <ul class="achievements-list">
            ${achievements
              .map(
                (a) =>
                  `<li class="achievement-item"><span class="achievement-bullet">🏆</span><span>${escapeHtml(
                    a
                  )}</span></li>`
              )
              .join("")}
        </ul>
    </section>
    `
      : "";

  let htmlOutput = template;
  htmlOutput = htmlOutput.replace("{{EMBEDDED_STYLES}}", embeddedStyles);
  htmlOutput = htmlOutput.replace('data-theme="cyberpunk"', `data-theme="${selectedTheme}"`);
  htmlOutput = htmlOutput.replace("{{PORTFOLIO_TITLE}}", `${name} - Portfolio`);
  htmlOutput = htmlOutput.replace("{{INITIALS}}", initials);
  htmlOutput = htmlOutput.replace("{{NAME}}", name);
  htmlOutput = htmlOutput.replace("{{HEADLINE_HTML}}", headlineHtml);
  htmlOutput = htmlOutput.replace("{{SUMMARY_HTML}}", summaryHtml);
  htmlOutput = htmlOutput.replace("{{CONTACT_HTML}}", contactHtml);
  htmlOutput = htmlOutput.replace("{{SKILLS_SECTION}}", skillsSection);
  htmlOutput = htmlOutput.replace("{{EXPERIENCE_SECTION}}", experienceSection);
  htmlOutput = htmlOutput.replace("{{EDUCATION_SECTION}}", educationSection);
  htmlOutput = htmlOutput.replace("{{PROJECTS_SECTION}}", projectsSection);
  htmlOutput = htmlOutput.replace("{{ACHIEVEMENTS_SECTION}}", achievementsSection);

  const fullOutputPath = path.resolve(outputPath);
  fs.writeFileSync(fullOutputPath, htmlOutput, "utf-8");

  return htmlOutput;
}

const WEB_STUDIO_HTML = `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>⚡ AI Resume Portfolio Studio</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800;900&family=Outfit:wght@600;700;800;900&family=Fira+Code:wght@400;500;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-dark: #070913;
            --card-bg: rgba(15, 23, 42, 0.9);
            --gradient-vibrant: linear-gradient(135deg, #6366f1 0%, #a855f7 35%, #ec4899 70%, #ff2d87 100%);
            --gradient-cyan: linear-gradient(135deg, #00f0ff 0%, #3b82f6 100%);
            --gradient-emerald: linear-gradient(135deg, #10b981 0%, #00f0ff 100%);
            --neon-cyan: #00f0ff;
            --neon-purple: #c084fc;
            --neon-pink: #ff2d87;
            --neon-amber: #fbbf24;
            --neon-emerald: #10b981;
            --text-main: #ffffff;
            --text-sub: #cbd5e1;
            --text-dim: #94a3b8;
            --border: rgba(255, 255, 255, 0.14);
            --border-glow: rgba(168, 85, 247, 0.4);
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background: var(--bg-dark);
            background-image: 
                radial-gradient(at 10% 10%, rgba(99, 102, 241, 0.3) 0px, transparent 50%),
                radial-gradient(at 90% 15%, rgba(236, 72, 153, 0.3) 0px, transparent 50%),
                radial-gradient(at 50% 60%, rgba(0, 240, 255, 0.18) 0px, transparent 60%),
                radial-gradient(at 80% 95%, rgba(168, 85, 247, 0.25) 0px, transparent 50%),
                radial-gradient(at 20% 90%, rgba(251, 191, 36, 0.15) 0px, transparent 50%);
            background-attachment: fixed;
            color: var(--text-main);
            padding: 2.5rem 1rem;
            min-height: 100vh;
        }
        .container {
            max-width: 1040px;
            margin: 0 auto;
            background: var(--card-bg);
            backdrop-filter: blur(24px);
            border-radius: 28px;
            border: 1px solid var(--border);
            box-shadow: 0 30px 80px rgba(0,0,0,0.7), 0 0 50px rgba(168, 85, 247, 0.15);
            overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg, rgba(26, 35, 60, 0.98) 0%, rgba(13, 19, 36, 0.98) 100%);
            padding: 2.75rem 3rem;
            border-bottom: 1px solid var(--border);
            position: relative;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1.5rem;
        }
        .header::after {
            content: ''; position: absolute; bottom: 0; left: 0; right: 0; height: 4px;
            background: var(--gradient-vibrant);
            box-shadow: 0 0 20px rgba(236, 72, 153, 0.8);
        }
        .header-title-group h1 {
            font-family: 'Outfit', sans-serif;
            font-size: 2.4rem; font-weight: 900; letter-spacing: -0.03em;
            background: linear-gradient(135deg, #ffffff 0%, #c7d2fe 50%, #f472b6 100%);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
            display: flex; align-items: center; gap: 0.75rem;
        }
        .header-title-group p { color: var(--text-sub); font-size: 1.05rem; margin-top: 0.4rem; font-weight: 500; }
        
        .header-badge {
            background: linear-gradient(135deg, rgba(0, 240, 255, 0.15) 0%, rgba(99, 102, 241, 0.2) 100%);
            border: 1px solid var(--neon-cyan);
            color: var(--neon-cyan);
            padding: 0.5rem 1.1rem;
            border-radius: 9999px;
            font-weight: 800;
            font-size: 0.85rem;
            letter-spacing: 0.05em;
            box-shadow: 0 0 15px rgba(0, 240, 255, 0.35);
            text-transform: uppercase;
        }

        .body-panel { padding: 2.75rem; display: flex; flex-direction: column; gap: 2.25rem; }
        
        .form-group { display: flex; flex-direction: column; gap: 0.85rem; }
        .label-row { font-weight: 800; font-size: 1.05rem; color: var(--text-main); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem; }

        /* Preset Chips */
        .sample-presets {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }
        .preset-btn {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.15);
            color: #e2e8f0;
            padding: 0.35rem 0.85rem;
            border-radius: 9999px;
            font-size: 0.8rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.2s ease;
        }
        .preset-btn:hover {
            background: rgba(168, 85, 247, 0.25);
            border-color: var(--neon-purple);
            color: #ffffff;
            transform: translateY(-1px);
        }

        /* PDF Upload Zone */
        .pdf-upload-box {
            border: 2px dashed rgba(168, 85, 247, 0.6);
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.08) 0%, rgba(168, 85, 247, 0.08) 50%, rgba(236, 72, 153, 0.08) 100%);
            border-radius: 20px;
            padding: 2.25rem 2rem;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            box-shadow: inset 0 0 30px rgba(168, 85, 247, 0.05);
        }
        .pdf-upload-box:hover {
            border-color: var(--neon-pink);
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(236, 72, 153, 0.15) 100%);
            box-shadow: 0 10px 40px rgba(236, 72, 153, 0.25), inset 0 0 30px rgba(236, 72, 153, 0.1);
            transform: translateY(-2px);
        }
        .pdf-upload-box input[type="file"] {
            position: absolute; top: 0; left: 0; width: 100%; height: 100%; opacity: 0; cursor: pointer;
        }
        .upload-icon { font-size: 2.8rem; margin-bottom: 0.5rem; filter: drop-shadow(0 0 10px rgba(0, 240, 255, 0.5)); }
        .upload-text { font-size: 1.2rem; font-weight: 800; color: #ffffff; letter-spacing: -0.01em; }
        .upload-subtext { font-size: 0.92rem; color: var(--neon-cyan); margin-top: 0.35rem; font-weight: 600; text-shadow: 0 0 10px rgba(0, 240, 255, 0.3); }

        textarea {
            width: 100%; padding: 1.25rem; background: rgba(8, 12, 22, 0.85);
            border: 1px solid var(--border); border-radius: 16px; color: #f8fafc;
            font-family: 'Fira Code', monospace; font-size: 0.92rem; min-height: 240px; resize: vertical;
            line-height: 1.6;
            transition: all 0.25s ease;
        }
        textarea:focus { outline: none; border-color: var(--neon-purple); box-shadow: 0 0 25px rgba(168, 85, 247, 0.4); }

        .tab-bar { display: flex; gap: 0.65rem; margin-bottom: -0.25rem; }
        .tab-btn {
            background: rgba(255, 255, 255, 0.05); border: 1px solid var(--border); color: var(--text-sub);
            padding: 0.65rem 1.4rem; border-radius: 12px 12px 0 0; cursor: pointer; font-weight: 800; font-size: 0.9rem;
            transition: all 0.2s ease;
        }
        .tab-btn.active { background: rgba(168, 85, 247, 0.3); color: white; border-color: var(--neon-purple); box-shadow: 0 -4px 15px rgba(168, 85, 247, 0.2); }

        .stats-bar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.82rem;
            color: var(--text-dim);
            font-weight: 600;
            padding: 0.3rem 0.5rem;
        }

        /* Theme Selector Grid */
        .theme-selector-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.85rem;
        }
        .theme-card {
            background: rgba(255, 255, 255, 0.04);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 1rem;
            display: flex;
            align-items: center;
            gap: 0.85rem;
            cursor: pointer;
            transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
        }
        .theme-card:hover {
            background: rgba(255, 255, 255, 0.08);
            border-color: var(--neon-purple);
            transform: translateY(-2px);
        }
        .theme-card.active {
            background: rgba(168, 85, 247, 0.2);
            border-color: var(--neon-pink);
            box-shadow: 0 0 20px rgba(236, 72, 153, 0.3);
        }
        .theme-card input[type="radio"] {
            display: none;
        }
        .theme-swatch {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            flex-shrink: 0;
            box-shadow: 0 0 10px rgba(0,0,0,0.4);
        }
        .theme-meta {
            display: flex;
            flex-direction: column;
            gap: 0.15rem;
        }
        .theme-name {
            font-size: 0.88rem;
            font-weight: 800;
            color: #ffffff;
        }
        .theme-desc {
            font-size: 0.72rem;
            color: var(--text-dim);
            line-height: 1.3;
        }

        .actions-bar { display: flex; gap: 1.25rem; flex-wrap: wrap; align-items: center; }
        .btn-submit {
            background: var(--gradient-vibrant); color: white; border: none; padding: 1.15rem 2.4rem; font-size: 1.15rem; font-weight: 900;
            border-radius: 16px; cursor: pointer; transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1); box-shadow: 0 8px 30px rgba(236, 72, 153, 0.5);
            display: inline-flex; align-items: center; gap: 0.75rem; letter-spacing: -0.01em;
        }
        .btn-submit:hover { transform: translateY(-3px) scale(1.02); box-shadow: 0 12px 40px rgba(255, 45, 135, 0.7); }
        .btn-submit:disabled { opacity: 0.5; transform: none; cursor: not-allowed; }

        .btn-download {
            background: var(--gradient-emerald); color: #022c22; border: none; text-decoration: none;
            padding: 1.15rem 2rem; font-size: 1.05rem; font-weight: 900; border-radius: 16px; display: inline-flex; align-items: center; gap: 0.75rem; transition: all 0.3s ease;
            cursor: pointer; box-shadow: 0 6px 20px rgba(16, 185, 129, 0.35);
        }
        .btn-download:hover { transform: translateY(-2px) scale(1.02); box-shadow: 0 10px 30px rgba(0, 240, 255, 0.6); color: #000000; }

        .btn-preview {
            background: var(--gradient-cyan); color: #030712; border: none; text-decoration: none;
            padding: 1.15rem 2rem; font-size: 1.05rem; font-weight: 900; border-radius: 16px; display: inline-flex; align-items: center; gap: 0.75rem; transition: all 0.3s ease;
            cursor: pointer; box-shadow: 0 6px 20px rgba(0, 240, 255, 0.35);
        }
        .btn-preview:hover { transform: translateY(-2px) scale(1.02); box-shadow: 0 10px 30px rgba(0, 240, 255, 0.7); color: #000000; }

        .status-box { padding: 1.35rem 1.6rem; border-radius: 16px; font-size: 1.05rem; display: none; font-weight: 700; }
        .status-success { background: rgba(16, 185, 129, 0.2); color: #6ee7b7; border: 1px solid rgba(16, 185, 129, 0.5); box-shadow: 0 0 20px rgba(16, 185, 129, 0.2); }
        .status-error { background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.5); box-shadow: 0 0 20px rgba(239, 68, 68, 0.2); }
        .status-loading { background: rgba(168, 85, 247, 0.2); color: #f5d0fe; border: 1px solid rgba(168, 85, 247, 0.5); box-shadow: 0 0 20px rgba(168, 85, 247, 0.2); }

        .json-preview { display: none; background: #060913; border: 1px solid var(--border); border-radius: 16px; padding: 1.75rem; font-family: 'Fira Code', monospace; font-size: 0.9rem; color: #38bdf8; max-height: 420px; overflow: auto; line-height: 1.5; }

        /* Preview Tab Frame */
        .preview-tab-wrapper {
            display: none;
            border: 1px solid var(--border);
            border-radius: 16px;
            overflow: hidden;
            background: #060913;
            height: 580px;
        }
        .preview-tab-wrapper iframe {
            width: 100%;
            height: 100%;
            border: none;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="header-title-group">
                <h1><span>⚡</span> AI Resume Portfolio Studio</h1>
                <p>Upload a PDF resume or paste raw text to create a high-impact responsive HTML portfolio.</p>
            </div>
            <div class="header-badge">✨ Gemini AI Powered</div>
        </div>

        <div class="body-panel">
            <!-- PDF Upload Box -->
            <div class="form-group">
                <div class="label-row">
                    <span>📄 1. Upload PDF Resume (.pdf):</span>
                    <span style="font-size: 0.85rem; color: var(--neon-cyan);">Supported: Standard PDF documents</span>
                </div>
                <div class="pdf-upload-box" id="dropZone">
                    <input type="file" id="pdfFileInput" accept=".pdf" onchange="handleFileSelect(this)">
                    <div class="upload-icon">⚡📄</div>
                    <div class="upload-text" id="uploadFileName">Click or Drag & Drop PDF Resume File Here</div>
                    <div class="upload-subtext">Instant automated text classification & extraction</div>
                </div>
            </div>

            <!-- Theme Picker -->
            <div class="form-group">
                <div class="label-row">
                    <span>🎨 2. Choose Visual Color Theme:</span>
                    <span style="font-size: 0.85rem; color: var(--neon-cyan);">Embedded High-Contrast Standalone Styles</span>
                </div>
                <div class="theme-selector-grid">
                    <label class="theme-card active" onclick="selectStudioTheme('cyberpunk', this)">
                        <input type="radio" name="studio_theme" value="cyberpunk" checked>
                        <div class="theme-swatch" style="background: linear-gradient(135deg, #00f0ff, #a855f7, #ff2d87);"></div>
                        <div class="theme-meta">
                            <span class="theme-name">🎨 Cyberpunk Neon</span>
                            <span class="theme-desc">Vibrant cyan, violet, hot pink on deep dark</span>
                        </div>
                    </label>
                    <label class="theme-card" onclick="selectStudioTheme('aurora', this)">
                        <input type="radio" name="studio_theme" value="aurora">
                        <div class="theme-swatch" style="background: linear-gradient(135deg, #10b981, #06b6d4, #3b82f6);"></div>
                        <div class="theme-meta">
                            <span class="theme-name">🌌 Aurora Emerald</span>
                            <span class="theme-desc">Lush emerald, mint teal & arctic blue glow</span>
                        </div>
                    </label>
                    <label class="theme-card" onclick="selectStudioTheme('sunset', this)">
                        <input type="radio" name="studio_theme" value="sunset">
                        <div class="theme-swatch" style="background: linear-gradient(135deg, #fbbf24, #ea580c, #ef4444);"></div>
                        <div class="theme-meta">
                            <span class="theme-name">⚡ Sunset Ember</span>
                            <span class="theme-desc">Volcanic gold, fiery amber & flame red</span>
                        </div>
                    </label>
                    <label class="theme-card" onclick="selectStudioTheme('sapphire', this)">
                        <input type="radio" name="studio_theme" value="sapphire">
                        <div class="theme-swatch" style="background: linear-gradient(135deg, #38bdf8, #6366f1, #c084fc);"></div>
                        <div class="theme-meta">
                            <span class="theme-name">💎 Sapphire Luxe</span>
                            <span class="theme-desc">Electric azure, indigo & royal violet</span>
                        </div>
                    </label>
                    <label class="theme-card" onclick="selectStudioTheme('light', this)">
                        <input type="radio" name="studio_theme" value="light">
                        <div class="theme-swatch" style="background: linear-gradient(135deg, #ffffff, #e0e7ff, #cbd5e1); border: 1px solid #94a3b8;"></div>
                        <div class="theme-meta">
                            <span class="theme-name">☀️ Modern Light</span>
                            <span class="theme-desc">Crisp white canvas with rich gradient accents</span>
                        </div>
                    </label>
                </div>
            </div>

            <!-- Resume Text Area & Tabs -->
            <div class="form-group">
                <div class="label-row">
                    <div class="tab-bar">
                        <button class="tab-btn active" onclick="switchTab('resume')">📝 Resume Text</button>
                        <button class="tab-btn" onclick="switchTab('preview')">🌐 Live Portfolio View</button>
                        <button class="tab-btn" onclick="switchTab('json')">🔍 JSON Structure</button>
                    </div>

                    <div class="sample-presets">
                        <span style="font-size: 0.82rem; color: var(--text-dim);">Presets:</span>
                        <button class="preset-btn" onclick="loadSample('sde')">💻 SDE Sample</button>
                        <button class="preset-btn" onclick="loadSample('aiml')">🤖 AI/ML Sample</button>
                        <button class="preset-btn" onclick="loadSample('clear')">🧹 Clear</button>
                    </div>
                </div>

                <div id="tabResume">
                    <textarea id="resumeText" oninput="updateStats()" placeholder="PDF text will populate automatically, or paste your resume text here directly...">{{RESUME_TEXT_VAL}}</textarea>
                    <div class="stats-bar">
                        <span id="charCount">0 characters • 0 words</span>
                        <span style="color: var(--neon-purple);">Ready to analyze with Gemini</span>
                    </div>
                </div>

                <div id="tabPreview" class="preview-tab-wrapper">
                    <iframe id="livePreviewFrame" src="/portfolio.html?t=1"></iframe>
                </div>

                <div id="tabJson">
                    <div id="jsonPreviewBox" class="json-preview">// Classified JSON payload will appear here after generation...</div>
                </div>
            </div>

            <div class="actions-bar">
                <button id="btnGenerate" class="btn-submit" onclick="processResume()">
                    <span>🚀 Generate Portfolio Webpage</span>
                </button>
                <button id="btnDownload" class="btn-download" onclick="triggerDownload()" style="display: {{VIEW_BTN_DISPLAY}};">
                    <span>📥 Download portfolio.html</span>
                </button>
                <a id="btnPreview" href="/portfolio.html?t=1" target="_blank" class="btn-preview" style="display: {{VIEW_BTN_DISPLAY}};">
                    <span>🌐 Open Fullscreen</span>
                </a>
            </div>

            <div id="statusBox" class="status-box"></div>
        </div>
    </div>

    <script>
        let generatedHtmlContent = null;
        let currentTheme = 'cyberpunk';

        function selectStudioTheme(theme, cardElem) {
            currentTheme = theme;
            document.querySelectorAll('.theme-card').forEach(c => c.classList.remove('active'));
            cardElem.classList.add('active');
            const radio = cardElem.querySelector('input[type="radio"]');
            if (radio) radio.checked = true;

            // If iframe is loaded, update its live theme
            try {
                const frame = document.getElementById('livePreviewFrame');
                if (frame && frame.contentDocument) {
                    frame.contentDocument.documentElement.setAttribute('data-theme', theme);
                }
            } catch(e) {}
        }

        const SAMPLES = {
            sde: \`Kriti Jaiswal
Software Development Engineer
Email: kriti.jaiswal@example.com | Phone: +1 (555) 234-5678
LinkedIn: linkedin.com/in/kriti-jaiswal | GitHub: github.com/kriti-dev

PROFESSIONAL SUMMARY
Results-driven Software Development Engineer with extensive experience building high-throughput microservices, scalable distributed backends, and cloud solutions using Java, Spring Boot, React, and AWS. Passionate about clean architecture and API design.

TECHNICAL SKILLS
Languages: Java, TypeScript, Python, C++, SQL, Go
Frameworks: Spring Boot, React, Node.js, Next.js, Express, Docker, Kubernetes
Databases: PostgreSQL, Redis, MongoDB, MySQL
Tools: AWS (EC2, S3, Lambda), Git, CI/CD Jenkins, Terraform, Kafka

WORK EXPERIENCE
Software Development Engineer Intern | GE Digital
Jan 2024 – July 2024
- Engineered resilient RESTful microservices with Spring Boot & PostgreSQL, cutting response latency by 35%.
- Implemented automated end-to-end integration tests using JUnit 5 & Mockito, achieving 94% test coverage.
- Optimized high-frequency SQL queries and Redis caching layers for analytics dashboards.

Software Engineering Fellow | Amazon ML Summer School
July 2022 – Aug 2022
- Developed supervised learning algorithms using PyTorch and Scikit-Learn with 96% accuracy on benchmark test sets.
- Built automated data processing pipelines for high-dimensional feature selection.

EDUCATION
Bachelor of Technology in Computer Science & Engineering
Lovely Professional University | 2020 – 2024 | CGPA: 8.8 / 10.0

PROJECTS
Women Security & Emergency Response App (Android, Firebase, Kotlin)
- Real-time location beacon with automated SOS dispatch to trusted contacts.
- Reached 10,000+ downloads with a 4.8-star Play Store rating.

Distributed Task Queue Engine (Go, Redis, Docker)
- High-performance distributed task scheduler handling 50,000 concurrent jobs per minute.

HONORS & ACHIEVEMENTS
- Top 50 Global Codeathon Finalist (GE Digital Competition)
- Solved 1,000+ Algorithmic Problems across LeetCode & Codeforces
- Hacktoberfest Open Source Contributor (8+ Accepted Merged Pull Requests)\`,

            aiml: \`Alex Rivera
Machine Learning & AI Engineer
Email: alex.rivera@example.com | Phone: +1 (555) 890-1234
LinkedIn: linkedin.com/in/alex-rivera-ai | GitHub: github.com/alexrivera-ai

PROFESSIONAL SUMMARY
AI Research & Machine Learning Engineer specializing in Large Language Models, Multi-Modal Systems, and scalable neural network architectures. Proven track record in training and deploying production deep learning models.

SKILLS
Machine Learning: PyTorch, TensorFlow, HuggingFace, Transformers, LangChain, vLLM
Programming: Python, C++, CUDA, TypeScript, SQL
Cloud & MLOps: AWS SageMaker, GCP Vertex AI, MLflow, Docker, Ray, Triton Inference Server

EXPERIENCE
Machine Learning Engineer | NeuroScale AI
2023 - Present
- Built and fine-tuned domain-specific LLMs with LoRA and QLoRA, achieving 28% higher accuracy on legal text parsing.
- Deployed real-time inference microservices on Kubernetes using Triton Server, serving 1M+ requests daily.

AI Research Assistant | Stanford Vision & Learning Lab
2021 - 2023
- Co-authored research on zero-shot multi-modal representation learning published at NeurIPS workshop.

EDUCATION
Master of Science in Computer Science (AI Track) - Stanford University | 2021 - 2023
Bachelor of Science in Computer Engineering - UC Berkeley | 2017 - 2021

PROJECTS
OmniVision Agent: Multi-modal vision-language assistant for automated medical report summarization.
NeuralCache: High-speed semantic embedding vector retrieval engine in Rust & CUDA.

ACHIEVEMENTS
- Kaggle Competitions Grandmaster (Top 0.1% worldwide)
- Best Paper Award Finalist (NeurIPS Workshop 2023)\`
        };

        function updateStats() {
            const val = document.getElementById('resumeText').value;
            const chars = val.length;
            const words = val.trim() ? val.trim().split(/\s+/).length : 0;
            document.getElementById('charCount').innerText = chars + ' characters • ' + words + ' words';
        }
        updateStats();

        function loadSample(type) {
            if (type === 'clear') {
                document.getElementById('resumeText').value = '';
            } else if (SAMPLES[type]) {
                document.getElementById('resumeText').value = SAMPLES[type];
            }
            updateStats();
        }

        async function handleFileSelect(input) {
            if (input.files && input.files[0]) {
                const file = input.files[0];
                document.getElementById('uploadFileName').innerText = 'Selected PDF: ' + file.name + ' (' + (file.size/1024).toFixed(1) + ' KB)';
                
                showStatus('⌛ Extracting text from PDF file with server parser...', 'loading');
                
                try {
                    const resp = await fetch('/api/extract-pdf', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/pdf' },
                        body: file
                    });
                    const res = await resp.json();

                    if (res.success) {
                        document.getElementById('resumeText').value = res.text;
                        updateStats();
                        showStatus('✅ PDF text extracted successfully! Click "Generate Portfolio Webpage" to build your portfolio.', 'success');
                    } else {
                        showStatus('❌ Failed to extract PDF: ' + res.error, 'error');
                    }
                } catch (err) {
                    showStatus('❌ Error reading PDF: ' + err.message, 'error');
                }
            }
        }

        function switchTab(tab) {
            const btns = document.querySelectorAll('.tab-btn');
            btns[0].classList.toggle('active', tab === 'resume');
            btns[1].classList.toggle('active', tab === 'preview');
            btns[2].classList.toggle('active', tab === 'json');

            document.getElementById('tabResume').style.display = (tab === 'resume') ? 'block' : 'none';
            document.getElementById('tabPreview').style.display = (tab === 'preview') ? 'block' : 'none';
            document.getElementById('tabJson').style.display = (tab === 'json') ? 'block' : 'none';
            document.getElementById('jsonPreviewBox').style.display = (tab === 'json') ? 'block' : 'none';

            if (tab === 'preview') {
                document.getElementById('livePreviewFrame').src = '/portfolio.html?t=' + new Date().getTime();
            }
        }

        async function processResume() {
            const resumeText = document.getElementById('resumeText').value.trim();
            const btnGenerate = document.getElementById('btnGenerate');
            const btnDownload = document.getElementById('btnDownload');
            const btnPreview = document.getElementById('btnPreview');

            if (!resumeText || resumeText.length < 50) {
                showStatus('⚠️ Please select a PDF or paste valid resume text (minimum 50 characters).', 'error');
                return;
            }

            btnGenerate.disabled = true;
            showStatus('⌛ Analyzing resume with Gemini AI & rendering bright high-contrast portfolio...', 'loading');

            try {
                const resp = await fetch('/api/generate', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ resume: resumeText, theme: currentTheme })
                });
                const data = await resp.json();

                if (data.success) {
                    generatedHtmlContent = data.html;
                    const engineLabel = data.engine ? (' (' + data.engine + ')') : '';
                    showStatus('✅ Portfolio generated successfully' + engineLabel + '! Preview is ready & file is downloading.', 'success');
                    
                    btnDownload.style.display = 'inline-flex';
                    btnPreview.style.display = 'inline-flex';
                    
                    if (data.data) {
                        document.getElementById('jsonPreviewBox').innerText = JSON.stringify(data.data, null, 2);
                    }

                    // Reload iframe
                    document.getElementById('livePreviewFrame').src = '/portfolio.html?t=' + new Date().getTime();

                    // Switch to live preview
                    switchTab('preview');

                    // Auto download generated portfolio.html
                    triggerDownload();
                } else {
                    showStatus('❌ Error: ' + (data.error || 'Failed to generate portfolio.'), 'error');
                }
            } catch (err) {
                showStatus('❌ Network / Server Error: ' + err.message, 'error');
            } finally {
                btnGenerate.disabled = false;
            }
        }

        function triggerDownload() {
            if (generatedHtmlContent) {
                const blob = new Blob([generatedHtmlContent], { type: 'text/html;charset=utf-8' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'portfolio.html';
                document.body.appendChild(a);
                a.click();
                document.body.removeChild(a);
                URL.revokeObjectURL(url);
            } else {
                window.location.href = '/download?' + new Date().getTime();
            }
        }

        function showStatus(msg, type) {
            const statusBox = document.getElementById('statusBox');
            statusBox.style.display = 'block';
            statusBox.className = 'status-box status-' + type;
            statusBox.innerHTML = msg;
        }
    </script>
</body>
</html>`;

// Routes

// Home route
app.get(["/", "/index.html"], (req: Request, res: Response) => {
  let resumeText = "";
  if (fs.existsSync("resume.txt")) {
    try {
      resumeText = fs.readFileSync("resume.txt", "utf-8");
    } catch {
      resumeText = "";
    }
  }

  const hasPortfolio = fs.existsSync("portfolio.html");
  const viewDisplay = hasPortfolio ? "inline-flex" : "none";

  let pageContent = WEB_STUDIO_HTML.replace("{{RESUME_TEXT_VAL}}", escapeHtml(resumeText));
  pageContent = pageContent.replace(/{{VIEW_BTN_DISPLAY}}/g, viewDisplay);

  res.setHeader("Content-Type", "text/html; charset=utf-8");
  res.send(pageContent);
});

// Static assets
app.get("/style.css", (req: Request, res: Response) => {
  if (fs.existsSync("style.css")) {
    res.setHeader("Content-Type", "text/css; charset=utf-8");
    res.sendFile(path.resolve("style.css"));
  } else {
    res.status(404).send("style.css not found.");
  }
});

app.get("/portfolio.html", (req: Request, res: Response) => {
  if (fs.existsSync("portfolio.html")) {
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    res.sendFile(path.resolve("portfolio.html"));
  } else {
    res.status(404).send("portfolio.html not found. Generate one first.");
  }
});

app.get("/download", (req: Request, res: Response) => {
  if (fs.existsSync("portfolio.html")) {
    res.download(path.resolve("portfolio.html"), "portfolio.html");
  } else {
    res.status(404).send("portfolio.html not found.");
  }
});

// PDF Extraction endpoint
app.post("/api/extract-pdf", async (req: Request, res: Response) => {
  try {
    const buffer = Buffer.isBuffer(req.body) ? req.body : Buffer.from(req.body);
    if (!buffer || buffer.length === 0) {
      res.status(400).json({ success: false, error: "No PDF data received." });
      return;
    }

    const pdfData = await pdfParse(buffer);
    const cleanedText = cleanResumeText(pdfData.text);
    if (!cleanedText) {
      res.status(400).json({ success: false, error: "No readable text could be extracted from PDF." });
      return;
    }

    res.json({ success: true, text: cleanedText });
  } catch (err: any) {
    res.status(500).json({ success: false, error: err.message || "Failed to parse PDF file." });
  }
});

// Generation endpoint
app.post("/api/generate", async (req: Request, res: Response) => {
  try {
    const rawResume = req.body?.resume || "";
    const userApiKey = req.body?.apiKey || "";
    const selectedTheme = req.body?.theme || "cyberpunk";
    const cleanedText = cleanResumeText(rawResume);
    const validation = validateResume(cleanedText);

    if (!validation.isValid) {
      res.status(400).json({ success: false, error: validation.error });
      return;
    }

    // Save resume.txt
    fs.writeFileSync(path.resolve("resume.txt"), cleanedText, "utf-8");

    let portfolioData: PortfolioData;
    let engineUsed = "Gemini AI";
    let statusNotice = "Parsed and classified with Gemini AI";

    try {
      const prompt = buildGeminiPrompt(cleanedText);
      const rawResponse = await callGemini(prompt, userApiKey);
      portfolioData = parseJsonResponse(rawResponse);
    } catch (aiErr: any) {
      console.warn("Gemini AI extraction unavailable or encountered error, activating Smart Heuristic Parser:", aiErr.message);
      portfolioData = heuristicExtractPortfolio(cleanedText);
      engineUsed = "Smart Resume Engine (Offline Fallback)";
      statusNotice = `Extracted with Smart Heuristic Parser (${aiErr.message || "API key unavailable"})`;
    }

    const htmlContent = generatePortfolioHtml(portfolioData, "template.html", "portfolio.html", selectedTheme);

    res.json({
      success: true,
      output: "portfolio.html",
      data: portfolioData,
      html: htmlContent,
      engine: engineUsed,
      notice: statusNotice,
    });
  } catch (err: any) {
    res.status(500).json({ success: false, error: err.message || "Failed to generate portfolio." });
  }
});

app.listen(PORT, HOST, () => {
  console.log(`AI Resume Portfolio Generator Studio running at http://${HOST}:${PORT}`);
});

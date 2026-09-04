import React, { useState, useRef } from 'react';
import { Download, Plus, X, FileCode2, Check } from 'lucide-react';
import JSZip from 'jszip';
import { saveAs } from 'file-saver';

// ---------------------------------------------------------------------------
// Dockerfile starter templates, keyed by language + package manager
// ---------------------------------------------------------------------------
const DOCKERFILE_TEMPLATES = {
  node: {
    npm: (port) => `FROM node:20-alpine AS builder
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM node:20-alpine
WORKDIR /app
ENV NODE_ENV=production
COPY --from=builder /app ./
EXPOSE ${port}
CMD ["npm", "start"]
`,
    yarn: (port) => `FROM node:20-alpine AS builder
WORKDIR /app
COPY package.json yarn.lock ./
RUN yarn install --frozen-lockfile
COPY . .
RUN yarn build

FROM node:20-alpine
WORKDIR /app
ENV NODE_ENV=production
COPY --from=builder /app ./
EXPOSE ${port}
CMD ["yarn", "start"]
`,
    pnpm: (port) => `FROM node:20-alpine AS builder
WORKDIR /app
RUN corepack enable
COPY package.json pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY . .
RUN pnpm build

FROM node:20-alpine
WORKDIR /app
RUN corepack enable
ENV NODE_ENV=production
COPY --from=builder /app ./
EXPOSE ${port}
CMD ["pnpm", "start"]
`,
  },
  python: {
    pip: (port) => `FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE ${port}
CMD ["python", "app.py"]
`,
    poetry: (port) => `FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir poetry
COPY pyproject.toml poetry.lock ./
RUN poetry config virtualenvs.create false && poetry install --no-root --only main
COPY . .
EXPOSE ${port}
CMD ["python", "app.py"]
`,
  },
  java: {
    maven: (port) => `FROM maven:3.9-eclipse-temurin-21 AS builder
WORKDIR /app
COPY pom.xml .
RUN mvn -B dependency:go-offline
COPY src ./src
RUN mvn -B package -DskipTests

FROM eclipse-temurin:21-jre-alpine
WORKDIR /app
COPY --from=builder /app/target/*.jar app.jar
EXPOSE ${port}
ENTRYPOINT ["java", "-jar", "app.jar"]
`,
    gradle: (port) => `FROM gradle:8-jdk21 AS builder
WORKDIR /app
COPY build.gradle settings.gradle ./
COPY src ./src
RUN gradle build -x test --no-daemon

FROM eclipse-temurin:21-jre-alpine
WORKDIR /app
COPY --from=builder /app/build/libs/*.jar app.jar
EXPOSE ${port}
ENTRYPOINT ["java", "-jar", "app.jar"]
`,
  },
};

const PACKAGE_MANAGERS = {
  node: ['npm', 'yarn', 'pnpm'],
  python: ['pip', 'poetry'],
  java: ['maven', 'gradle'],
};

const LANGUAGE_LABELS = { node: 'Node.js', python: 'Python', java: 'Java (Spring)' };

// ---------------------------------------------------------------------------
// Generated-file builders
// ---------------------------------------------------------------------------
function buildDockerignore(language) {
  const common = ['.git', '.gitignore', '.env', '*.md', '.DS_Store'];
  const byLang = {
    node: ['node_modules', 'npm-debug.log', 'dist', 'coverage'],
    python: ['__pycache__/', '*.pyc', '.venv/', 'venv/', '.pytest_cache/'],
    java: ['target/', 'build/', '.gradle/', '*.class'],
  };
  return [...byLang[language], ...common].join('\n') + '\n';
}

function buildGitignore(language) {
  const byLang = {
    node: [
      'node_modules/', 'dist/', 'build/', 'coverage/', 'npm-debug.log*',
      'yarn-error.log*', '.pnpm-debug.log*',
    ],
    python: [
      '__pycache__/', '*.py[cod]', '.venv/', 'venv/', '.pytest_cache/',
      '*.egg-info/', 'dist/', 'build/',
    ],
    java: ['target/', 'build/', '.gradle/', '*.class', '.mvn/', 'out/'],
  };
  const common = ['.env', '.env.local', '.DS_Store', '*.log', '.idea/', '.vscode/'];
  return [...byLang[language], ...common].join('\n') + '\n';
}

function buildEnvExample(envVars) {
  if (envVars.length === 0) return '# No environment variables defined yet\n';
  return envVars.map((v) => `${v.name}=`).join('\n') + '\n';
}

function buildReadme({ projectName, language, packageManager, port, envVars }) {
  const runHint = {
    node: `docker build -t ${projectName || 'app'} .\ndocker run -p ${port}:${port} --env-file .env ${projectName || 'app'}`,
    python: `docker build -t ${projectName || 'app'} .\ndocker run -p ${port}:${port} --env-file .env ${projectName || 'app'}`,
    java: `docker build -t ${projectName || 'app'} .\ndocker run -p ${port}:${port} --env-file .env ${projectName || 'app'}`,
  };

  const envTable =
    envVars.length > 0
      ? `| Variable | Description |\n|---|---|\n${envVars
          .map((v) => `| \`${v.name}\` | ${v.description || '_add description_'} |`)
          .join('\n')}`
      : '_No environment variables defined yet._';

  return `# ${projectName || 'Project name'}

## Stack

- Language: ${LANGUAGE_LABELS[language]}
- Package manager: ${packageManager}
- Port: ${port}

## Getting started

1. Copy \`.env.example\` to \`.env\` and fill in real values.
2. Build and run with Docker:

\`\`\`bash
${runHint[language]}
\`\`\`

The app will be available on port ${port}.

## Environment variables

${envTable}
`;
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------
export default function ProjectScaffoldGenerator() {
  const [projectName, setProjectName] = useState('my-service');
  const [language, setLanguage] = useState('node');
  const [packageManager, setPackageManager] = useState('npm');
  const [port, setPort] = useState('3000');
  const [envVars, setEnvVars] = useState([{ name: 'PORT', description: 'Port the app listens on' }]);
  const [newEnvName, setNewEnvName] = useState('');

  const [dockerfileContent, setDockerfileContent] = useState(
    DOCKERFILE_TEMPLATES.node.npm('3000')
  );
  const [dockerfileEdited, setDockerfileEdited] = useState(false);
  const [pendingLanguage, setPendingLanguage] = useState(null); // holds { language, packageManager } while confirming
  const [activeTab, setActiveTab] = useState('Dockerfile');
  const [copiedTab, setCopiedTab] = useState(null);

  const dockerfileRef = useRef(null);

  const currentTemplate = () =>
    DOCKERFILE_TEMPLATES[language][packageManager](port);

  const applyLanguageChange = (nextLanguage, nextPM) => {
    setLanguage(nextLanguage);
    setPackageManager(nextPM);
    setDockerfileContent(DOCKERFILE_TEMPLATES[nextLanguage][nextPM](port));
    setDockerfileEdited(false);
  };

  const handleLanguageSelect = (nextLanguage) => {
    const nextPM = PACKAGE_MANAGERS[nextLanguage][0];
    if (dockerfileEdited && dockerfileContent !== currentTemplate()) {
      setPendingLanguage({ language: nextLanguage, packageManager: nextPM });
    } else {
      applyLanguageChange(nextLanguage, nextPM);
    }
  };

  const handlePackageManagerSelect = (nextPM) => {
    if (dockerfileEdited && dockerfileContent !== currentTemplate()) {
      setPendingLanguage({ language, packageManager: nextPM });
    } else {
      applyLanguageChange(language, nextPM);
    }
  };

  const downloadDockerfileThenSwitch = () => {
    const blob = new Blob([dockerfileContent], { type: 'text/plain' });
    saveAs(blob, 'Dockerfile');
    if (pendingLanguage) applyLanguageChange(pendingLanguage.language, pendingLanguage.packageManager);
    setPendingLanguage(null);
  };

  const discardAndSwitch = () => {
    if (pendingLanguage) applyLanguageChange(pendingLanguage.language, pendingLanguage.packageManager);
    setPendingLanguage(null);
  };

  const addEnvVar = () => {
    const name = newEnvName.trim();
    if (!name) return;
    if (envVars.some((v) => v.name === name)) return;
    setEnvVars([...envVars, { name, description: '' }]);
    setNewEnvName('');
  };

  const removeEnvVar = (name) => setEnvVars(envVars.filter((v) => v.name !== name));

  const updateEnvDescription = (name, description) =>
    setEnvVars(envVars.map((v) => (v.name === name ? { ...v, description } : v)));

  const files = {
    Dockerfile: dockerfileContent,
    '.dockerignore': buildDockerignore(language),
    '.env.example': buildEnvExample(envVars),
    '.gitignore': buildGitignore(language),
    'README.md': buildReadme({ projectName, language, packageManager, port, envVars }),
  };

  const downloadOne = (name) => {
    const blob = new Blob([files[name]], { type: 'text/plain' });
    saveAs(blob, name);
  };

  const copyOne = async (name) => {
    try {
      await navigator.clipboard.writeText(files[name]);
      setCopiedTab(name);
      setTimeout(() => setCopiedTab(null), 1500);
    } catch (e) {
      // clipboard may be unavailable in some embed contexts; no-op
    }
  };

  const downloadAll = async () => {
    const zip = new JSZip();
    Object.entries(files).forEach(([name, content]) => zip.file(name, content));
    const blob = await zip.generateAsync({ type: 'blob' });
    saveAs(blob, `${projectName || 'project'}-scaffold.zip`);
  };

  const tabNames = Object.keys(files);

  return (
    <div className="w-full h-full bg-slate-950 text-slate-100 flex flex-col">
      <div className="grid grid-cols-1 lg:grid-cols-[360px_1fr] flex-1 min-h-0">
        {/* ---------------- Form column ---------------- */}
        <div className="border-r border-slate-800 p-5 space-y-6 overflow-y-auto">
          <div>
            <h2 className="text-sm font-semibold tracking-wide text-slate-300 mb-4">
              Project setup
            </h2>

            <label className="block text-xs text-slate-400 mb-1">Project name</label>
            <input
              value={projectName}
              onChange={(e) => setProjectName(e.target.value)}
              className="w-full mb-4 bg-slate-900 border border-slate-700 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-sky-500"
              placeholder="my-service"
            />

            <label className="block text-xs text-slate-400 mb-1">Language</label>
            <div className="flex gap-2 mb-4">
              {Object.keys(LANGUAGE_LABELS).map((lang) => (
                <button
                  key={lang}
                  onClick={() => handleLanguageSelect(lang)}
                  className={`flex-1 text-xs px-2 py-2 rounded border transition-colors ${
                    language === lang
                      ? 'bg-sky-600 border-sky-500 text-white'
                      : 'bg-slate-900 border-slate-700 text-slate-300 hover:border-slate-500'
                  }`}
                >
                  {LANGUAGE_LABELS[lang]}
                </button>
              ))}
            </div>

            <label className="block text-xs text-slate-400 mb-1">Package manager</label>
            <div className="flex gap-2 mb-4">
              {PACKAGE_MANAGERS[language].map((pm) => (
                <button
                  key={pm}
                  onClick={() => handlePackageManagerSelect(pm)}
                  className={`flex-1 text-xs px-2 py-2 rounded border transition-colors ${
                    packageManager === pm
                      ? 'bg-sky-600 border-sky-500 text-white'
                      : 'bg-slate-900 border-slate-700 text-slate-300 hover:border-slate-500'
                  }`}
                >
                  {pm}
                </button>
              ))}
            </div>

            <label className="block text-xs text-slate-400 mb-1">Port</label>
            <input
              value={port}
              onChange={(e) => setPort(e.target.value.replace(/[^0-9]/g, ''))}
              className="w-full mb-1 bg-slate-900 border border-slate-700 rounded px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-sky-500"
              placeholder="3000"
            />
            <p className="text-[11px] text-slate-500 mb-4">
              Changing the port only updates the EXPOSE line if you haven't hand-edited the Dockerfile.
            </p>
          </div>

          <div>
            <h2 className="text-sm font-semibold tracking-wide text-slate-300 mb-3">
              Environment variables
            </h2>
            <div className="space-y-2 mb-3">
              {envVars.map((v) => (
                <div key={v.name} className="bg-slate-900 border border-slate-700 rounded px-3 py-2">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-mono text-sky-300">{v.name}</span>
                    <button onClick={() => removeEnvVar(v.name)} className="text-slate-500 hover:text-red-400">
                      <X size={14} />
                    </button>
                  </div>
                  <input
                    value={v.description}
                    onChange={(e) => updateEnvDescription(v.name, e.target.value)}
                    placeholder="description (optional)"
                    className="w-full mt-1 bg-transparent text-[11px] text-slate-400 focus:outline-none placeholder:text-slate-600"
                  />
                </div>
              ))}
            </div>
            <div className="flex gap-2">
              <input
                value={newEnvName}
                onChange={(e) => setNewEnvName(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && addEnvVar()}
                placeholder="VAR_NAME"
                className="flex-1 bg-slate-900 border border-slate-700 rounded px-3 py-2 text-xs font-mono focus:outline-none focus:ring-2 focus:ring-sky-500"
              />
              <button
                onClick={addEnvVar}
                className="px-3 py-2 rounded bg-slate-800 border border-slate-700 hover:border-sky-500 text-slate-300"
              >
                <Plus size={14} />
              </button>
            </div>
          </div>

          <button
            onClick={downloadAll}
            className="w-full flex items-center justify-center gap-2 bg-sky-600 hover:bg-sky-500 text-white text-sm font-medium py-2.5 rounded transition-colors"
          >
            <Download size={16} />
            Download all files (.zip)
          </button>
        </div>

        {/* ---------------- Preview column ---------------- */}
        <div className="flex flex-col min-h-0">
          <div className="flex border-b border-slate-800 overflow-x-auto">
            {tabNames.map((name) => (
              <button
                key={name}
                onClick={() => setActiveTab(name)}
                className={`flex items-center gap-2 px-4 py-3 text-xs font-mono whitespace-nowrap border-b-2 transition-colors ${
                  activeTab === name
                    ? 'border-sky-500 text-white'
                    : 'border-transparent text-slate-500 hover:text-slate-300'
                }`}
              >
                <FileCode2 size={13} />
                {name}
              </button>
            ))}
          </div>

          <div className="flex items-center justify-between px-4 py-2 border-b border-slate-800 bg-slate-900/40">
            <span className="text-xs text-slate-500">{activeTab}</span>
            <div className="flex gap-3">
              <button
                onClick={() => copyOne(activeTab)}
                className="text-xs text-slate-400 hover:text-white flex items-center gap-1"
              >
                {copiedTab === activeTab ? <Check size={13} /> : null}
                {copiedTab === activeTab ? 'Copied' : 'Copy'}
              </button>
              <button
                onClick={() => downloadOne(activeTab)}
                className="text-xs text-slate-400 hover:text-white flex items-center gap-1"
              >
                <Download size={13} />
                Download
              </button>
            </div>
          </div>

          <div className="flex-1 min-h-0 p-4">
            {activeTab === 'Dockerfile' ? (
              <textarea
                ref={dockerfileRef}
                value={dockerfileContent}
                onChange={(e) => {
                  setDockerfileContent(e.target.value);
                  setDockerfileEdited(true);
                }}
                spellCheck={false}
                className="w-full h-full min-h-[400px] bg-slate-900 border border-slate-800 rounded p-3 text-xs font-mono text-slate-200 resize-none focus:outline-none focus:ring-2 focus:ring-sky-500"
              />
            ) : (
              <pre className="w-full h-full min-h-[400px] bg-slate-900 border border-slate-800 rounded p-3 text-xs font-mono text-slate-300 overflow-auto whitespace-pre-wrap">
                {files[activeTab]}
              </pre>
            )}
          </div>
        </div>
      </div>

      {/* ---------------- Confirm dialog on language switch ---------------- */}
      {pendingLanguage && (
        <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50">
          <div className="bg-slate-900 border border-slate-700 rounded-lg p-5 max-w-sm w-full">
            <h3 className="text-sm font-semibold text-white mb-2">Dockerfile has unsaved edits</h3>
            <p className="text-xs text-slate-400 mb-4">
              Switching to {LANGUAGE_LABELS[pendingLanguage.language]} ({pendingLanguage.packageManager}) will
              replace your current Dockerfile with a new template. Download your edits first?
            </p>
            <div className="flex gap-2">
              <button
                onClick={downloadDockerfileThenSwitch}
                className="flex-1 bg-sky-600 hover:bg-sky-500 text-white text-xs font-medium py-2 rounded"
              >
                Download &amp; switch
              </button>
              <button
                onClick={discardAndSwitch}
                className="flex-1 bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium py-2 rounded"
              >
                Discard &amp; switch
              </button>
            </div>
            <button
              onClick={() => setPendingLanguage(null)}
              className="w-full text-center text-[11px] text-slate-500 hover:text-slate-300 mt-3"
            >
              Cancel
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

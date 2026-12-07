#define AppName "黑市刷金助手"
#define AppSlug "starrail-gold-farm"
#define AppExeName AppSlug + ".exe"

[Setup]
AppId={{87CCF1A4-54B2-4E2F-A625-6485413D6D27}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName}
SetupIconFile=app.ico
UninstallDisplayName={#AppName}
UninstallDisplayIcon={app}\{#AppExeName}
DefaultDirName={autopf}\{#AppSlug}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=admin
RestartApplications=no
OutputDir=..\dist\installer
OutputBaseFilename={#AppSlug}_v{#AppVersion}
VersionInfoVersion={#AppVersion}
Compression=lzma2
SolidCompression=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\{#AppSlug}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

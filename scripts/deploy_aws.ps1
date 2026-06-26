param(
  [string]$ProjectName = "bytevion2",
  [string]$StackName = "bytevion2",
  [string]$Region = "",
  [int]$DesiredCount = 1,
  [string]$CertificateArn = "",
  [string]$CustomDomainName = "",
  [string]$AdminDomainName = "",
  [string]$PublicApiUrl = "",
  [string]$PublicWebOrigin = "",
  [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
  $PSNativeCommandUseErrorActionPreference = $false
}
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

function Invoke-Json {
  param([string[]]$CliArgs)
  $json = & aws @CliArgs --output json
  if ($LASTEXITCODE -ne 0) {
    throw "AWS command failed: aws $($CliArgs -join ' ')"
  }
  if (-not $json) {
    return $null
  }
  return $json | ConvertFrom-Json
}

function Invoke-Text {
  param([string[]]$CliArgs)
  $text = & aws @CliArgs --output text
  if ($LASTEXITCODE -ne 0) {
    throw "AWS command failed: aws $($CliArgs -join ' ')"
  }
  return [string]$text
}

function New-Token {
  param([int]$Length = 48)
  $chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
  $bytes = New-Object byte[] $Length
  $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
  try {
    $rng.GetBytes($bytes)
  } finally {
    $rng.Dispose()
  }
  $buffer = New-Object System.Text.StringBuilder
  foreach ($byte in $bytes) {
    [void]$buffer.Append($chars[$byte % $chars.Length])
  }
  return $buffer.ToString()
}

function Ensure-EcrRepository {
  param([string]$Name)
  try {
    Invoke-Json @("ecr", "describe-repositories", "--repository-names", $Name, "--region", $Region) | Out-Null
  } catch {
    Invoke-Json @("ecr", "create-repository", "--repository-name", $Name, "--image-scanning-configuration", "scanOnPush=true", "--region", $Region) | Out-Null
  }
}

function Ensure-CodeBuildRole {
  param([string]$RoleName)
  $trustPath = Join-Path $env:TEMP "$RoleName-trust.json"
  $policyPath = Join-Path $env:TEMP "$RoleName-policy.json"
  @'
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": { "Service": "codebuild.amazonaws.com" },
      "Action": "sts:AssumeRole"
    }
  ]
}
'@ | Set-Content -Path $trustPath -Encoding ascii
  try {
    Invoke-Json @("iam", "get-role", "--role-name", $RoleName) | Out-Null
  } catch {
    Invoke-Json @("iam", "create-role", "--role-name", $RoleName, "--assume-role-policy-document", "file://$trustPath") | Out-Null
    Start-Sleep -Seconds 8
  }
  @'
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "ecr:GetAuthorizationToken",
        "ecr:BatchCheckLayerAvailability",
        "ecr:CompleteLayerUpload",
        "ecr:DescribeRepositories",
        "ecr:InitiateLayerUpload",
        "ecr:PutImage",
        "ecr:UploadLayerPart"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "logs:CreateLogGroup",
        "logs:CreateLogStream",
        "logs:PutLogEvents"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:GetObjectVersion",
        "s3:PutObject"
      ],
      "Resource": "*"
    }
  ]
}
'@ | Set-Content -Path $policyPath -Encoding ascii
  Invoke-Json @("iam", "put-role-policy", "--role-name", $RoleName, "--policy-name", "$RoleName-policy", "--policy-document", "file://$policyPath") | Out-Null
  return (Invoke-Json @("iam", "get-role", "--role-name", $RoleName)).Role.Arn
}

function Ensure-Bucket {
  param([string]$BucketName)
  $exists = $false
  try {
    & aws s3api head-bucket --bucket $BucketName 2>$null
    $exists = $LASTEXITCODE -eq 0
  } catch {
    $exists = $false
  }
  if (-not $exists) {
    if ($Region -eq "us-east-1") {
      & aws s3api create-bucket --bucket $BucketName --region $Region | Out-Null
    } else {
      & aws s3api create-bucket --bucket $BucketName --region $Region --create-bucket-configuration "LocationConstraint=$Region" | Out-Null
    }
    if ($LASTEXITCODE -ne 0) {
      throw "BYTE_AWS_BUCKET_CREATE_FAILED"
    }
  }
}

function Ensure-CodeBuildProject {
  param(
    [string]$Project,
    [string]$RoleArn,
    [string]$Bucket,
    [string]$Key,
    [string]$AccountId,
    [string]$ApiRepositoryUri,
    [string]$WebRepositoryUri,
    [string]$ImageTag
  )
  $sourceLocation = "$Bucket/$Key"
  $envVars = @(
    @{ name = "AWS_ACCOUNT_ID"; value = $AccountId; type = "PLAINTEXT" },
    @{ name = "AWS_DEFAULT_REGION"; value = $Region; type = "PLAINTEXT" },
    @{ name = "API_REPOSITORY_URI"; value = $ApiRepositoryUri; type = "PLAINTEXT" },
    @{ name = "WEB_REPOSITORY_URI"; value = $WebRepositoryUri; type = "PLAINTEXT" },
    @{ name = "IMAGE_TAG"; value = $ImageTag; type = "PLAINTEXT" },
    @{ name = "DEPLOY_BUCKET"; value = $Bucket; type = "PLAINTEXT" }
  )
  $payload = @{
    name = $Project
    source = @{
      type = "S3"
      location = $sourceLocation
      buildspec = "deploy/aws/buildspec.yml"
    }
    artifacts = @{ type = "NO_ARTIFACTS" }
    environment = @{
      type = "LINUX_CONTAINER"
      image = "aws/codebuild/standard:7.0"
      computeType = "BUILD_GENERAL1_MEDIUM"
      privilegedMode = $true
      environmentVariables = $envVars
    }
    serviceRole = $RoleArn
    timeoutInMinutes = 60
    queuedTimeoutInMinutes = 60
  }
  $payloadPath = Join-Path $env:TEMP "$Project-codebuild.json"
  $payload | ConvertTo-Json -Depth 10 | Set-Content -Path $payloadPath -Encoding ascii
  $existing = & aws codebuild batch-get-projects --names $Project --region $Region --query "projects[0].name" --output text
  if ($existing -eq $Project) {
    Invoke-Json @("codebuild", "update-project", "--cli-input-json", "file://$payloadPath", "--region", $Region) | Out-Null
  } else {
    Invoke-Json @("codebuild", "create-project", "--cli-input-json", "file://$payloadPath", "--region", $Region) | Out-Null
  }
}

function Start-ImageBuild {
  param([string]$Project)
  $build = Invoke-Json @("codebuild", "start-build", "--project-name", $Project, "--region", $Region)
  $buildId = $build.build.id
  Write-Host "Byte AWS build started: $buildId"
  while ($true) {
    Start-Sleep -Seconds 20
    $state = Invoke-Json @("codebuild", "batch-get-builds", "--ids", $buildId, "--region", $Region)
    $status = [string]$state.builds[0].buildStatus
    Write-Host "Byte AWS build status: $status"
    if ($status -in @("SUCCEEDED", "FAILED", "FAULT", "STOPPED", "TIMED_OUT")) {
      if ($status -ne "SUCCEEDED") {
        $logs = $state.builds[0].logs
        if ($logs.deepLink) {
          Write-Host "Build logs: $($logs.deepLink)"
        }
        throw "BYTE_AWS_IMAGE_BUILD_$status"
      }
      return
    }
  }
}

function Test-StackExists {
  param([string]$Name)
  & aws cloudformation describe-stacks --stack-name $Name --region $Region --query "Stacks[0].StackName" --output text 2>$null | Out-Null
  return $LASTEXITCODE -eq 0
}

if (-not $Region) {
  $Region = (& aws configure get region).Trim()
  if (-not $Region) {
    $Region = "us-east-1"
  }
}

$accountId = (Invoke-Json @("sts", "get-caller-identity", "--region", $Region)).Account
$imageTag = (git rev-parse --short=12 HEAD).Trim()
$apiRepo = "$ProjectName/api"
$webRepo = "$ProjectName/web"
$apiRepositoryUri = "$accountId.dkr.ecr.$Region.amazonaws.com/$apiRepo"
$webRepositoryUri = "$accountId.dkr.ecr.$Region.amazonaws.com/$webRepo"

Ensure-EcrRepository $apiRepo
Ensure-EcrRepository $webRepo

if (-not $SkipBuild) {
  $bucket = "$ProjectName-deploy-$accountId-$Region".ToLower()
  $key = "source/$imageTag.zip"
  $archivePath = Join-Path $root ".runtime\aws-source-$imageTag.zip"
  New-Item -ItemType Directory -Force -Path (Split-Path $archivePath) | Out-Null
  git archive --format zip --output $archivePath HEAD
  if ($LASTEXITCODE -ne 0) {
    throw "BYTE_AWS_SOURCE_ARCHIVE_FAILED"
  }
  Ensure-Bucket $bucket
  & aws s3 cp $archivePath "s3://$bucket/$key" --region $Region | Out-Host
  if ($LASTEXITCODE -ne 0) {
    throw "BYTE_AWS_SOURCE_UPLOAD_FAILED"
  }
  $roleArn = Ensure-CodeBuildRole "$ProjectName-codebuild"
  Ensure-CodeBuildProject "$ProjectName-build" $roleArn $bucket $key $accountId $apiRepositoryUri $webRepositoryUri $imageTag
  Start-ImageBuild "$ProjectName-build"
}

$vpcId = (Invoke-Text @("ec2", "describe-vpcs", "--filters", "Name=is-default,Values=true", "--query", "Vpcs[0].VpcId", "--region", $Region)).Trim()
if (-not $vpcId -or $vpcId -eq "None") {
  throw "BYTE_AWS_DEFAULT_VPC_NOT_FOUND"
}
$subnetText = (Invoke-Text @("ec2", "describe-subnets", "--filters", "Name=vpc-id,Values=$vpcId", "--query", "Subnets[?MapPublicIpOnLaunch==``true``].SubnetId", "--region", $Region)).Trim()
$subnets = @($subnetText -split "\s+" | Where-Object { $_ })
if ($subnets.Count -lt 2) {
  throw "BYTE_AWS_PUBLIC_SUBNETS_NOT_FOUND"
}
$subnetCsv = ($subnets | Select-Object -First 3) -join ","

$templatePath = (Resolve-Path (Join-Path $root "deploy\aws\cloudformation.yml")).Path
$stackExists = Test-StackExists $StackName

if ($stackExists) {
  $existingParameters = Invoke-Json @("cloudformation", "describe-stacks", "--stack-name", $StackName, "--region", $Region, "--query", "Stacks[0].Parameters")
  $existingParameterKeys = @($existingParameters | ForEach-Object { $_.ParameterKey })
  $stackParameters = @(
    @{ ParameterKey = "ProjectName"; ParameterValue = $ProjectName },
    @{ ParameterKey = "VpcId"; ParameterValue = $vpcId },
    @{ ParameterKey = "SubnetIds"; ParameterValue = $subnetCsv },
    @{ ParameterKey = "ApiImageUri"; ParameterValue = "$apiRepositoryUri`:$imageTag" },
    @{ ParameterKey = "WebImageUri"; ParameterValue = "$webRepositoryUri`:$imageTag" },
    @{ ParameterKey = "DatabaseName"; UsePreviousValue = $true },
    @{ ParameterKey = "DatabaseUsername"; UsePreviousValue = $true },
    @{ ParameterKey = "DatabasePassword"; UsePreviousValue = $true },
    @{ ParameterKey = "ByteSecret"; UsePreviousValue = $true },
    @{ ParameterKey = "DesiredCount"; ParameterValue = "$DesiredCount" }
  )
  if ($CertificateArn) {
    $stackParameters += @{ ParameterKey = "CertificateArn"; ParameterValue = $CertificateArn }
  } elseif ($existingParameterKeys -contains "CertificateArn") {
    $stackParameters += @{ ParameterKey = "CertificateArn"; UsePreviousValue = $true }
  }
  if ($CustomDomainName) {
    $stackParameters += @{ ParameterKey = "CustomDomainName"; ParameterValue = $CustomDomainName }
  } elseif ($existingParameterKeys -contains "CustomDomainName") {
    $stackParameters += @{ ParameterKey = "CustomDomainName"; UsePreviousValue = $true }
  }
  if ($AdminDomainName) {
    $stackParameters += @{ ParameterKey = "AdminDomainName"; ParameterValue = $AdminDomainName }
  } elseif ($existingParameterKeys -contains "AdminDomainName") {
    $stackParameters += @{ ParameterKey = "AdminDomainName"; UsePreviousValue = $true }
  }
  if ($PublicApiUrl) {
    $stackParameters += @{ ParameterKey = "PublicApiUrl"; ParameterValue = $PublicApiUrl }
  } elseif ($existingParameterKeys -contains "PublicApiUrl") {
    $stackParameters += @{ ParameterKey = "PublicApiUrl"; UsePreviousValue = $true }
  }
  if ($PublicWebOrigin) {
    $stackParameters += @{ ParameterKey = "PublicWebOrigin"; ParameterValue = $PublicWebOrigin }
  } elseif ($existingParameterKeys -contains "PublicWebOrigin") {
    $stackParameters += @{ ParameterKey = "PublicWebOrigin"; UsePreviousValue = $true }
  }
  # Razorpay billing keys are set out-of-band (NoEcho params, never committed); preserve them across deploys.
  foreach ($rzpKey in @("RazorpayKeyId", "RazorpayKeySecret", "RazorpayWebhookSecret")) {
    if ($existingParameterKeys -contains $rzpKey) {
      $stackParameters += @{ ParameterKey = $rzpKey; UsePreviousValue = $true }
    }
  }
  $stackParametersPath = Join-Path $env:TEMP "$StackName-stack-parameters.json"
  $stackParameters | ConvertTo-Json -Depth 4 | Set-Content -Path $stackParametersPath -Encoding ascii
  $updateOutput = & aws cloudformation update-stack --region $Region --stack-name $StackName --template-body "file://$templatePath" --capabilities CAPABILITY_NAMED_IAM --parameters "file://$stackParametersPath" 2>&1
  $updateExitCode = $LASTEXITCODE
  $updateOutput | Out-Host
  if ($updateExitCode -ne 0) {
    if (($updateOutput -join "`n") -notmatch "No updates are to be performed") {
      throw "BYTE_AWS_STACK_DEPLOY_FAILED"
    }
  } else {
    & aws cloudformation wait stack-update-complete --stack-name $StackName --region $Region
    if ($LASTEXITCODE -ne 0) {
      throw "BYTE_AWS_STACK_DEPLOY_FAILED"
    }
  }
} else {
  $dbPassword = New-Token 32
  $byteSecret = New-Token 64
  $parameterOverrides = @(
    "ProjectName=$ProjectName",
    "VpcId=$vpcId",
    "SubnetIds=$subnetCsv",
    "ApiImageUri=$apiRepositoryUri`:$imageTag",
    "WebImageUri=$webRepositoryUri`:$imageTag",
    "DatabasePassword=$dbPassword",
    "ByteSecret=$byteSecret",
    "DesiredCount=$DesiredCount"
  )
  if ($CertificateArn) {
    $parameterOverrides += "CertificateArn=$CertificateArn"
  }
  if ($CustomDomainName) {
    $parameterOverrides += "CustomDomainName=$CustomDomainName"
  }
  if ($AdminDomainName) {
    $parameterOverrides += "AdminDomainName=$AdminDomainName"
  }
  if ($PublicApiUrl) {
    $parameterOverrides += "PublicApiUrl=$PublicApiUrl"
  }
  if ($PublicWebOrigin) {
    $parameterOverrides += "PublicWebOrigin=$PublicWebOrigin"
  }
  $deployArgs = @(
    "cloudformation",
    "deploy",
    "--region",
    $Region,
    "--stack-name",
    $StackName,
    "--template-file",
    $templatePath,
    "--capabilities",
    "CAPABILITY_NAMED_IAM",
    "--parameter-overrides"
  ) + $parameterOverrides
  & aws @deployArgs | Out-Host
  if ($LASTEXITCODE -ne 0) {
    throw "BYTE_AWS_STACK_DEPLOY_FAILED"
  }
}

$outputs = Invoke-Json @("cloudformation", "describe-stacks", "--stack-name", $StackName, "--region", $Region, "--query", "Stacks[0].Outputs")
$serviceUrl = ($outputs | Where-Object { $_.OutputKey -eq "ServiceUrl" }).OutputValue
Write-Host "Byte AWS deployment ready: $serviceUrl"

Write-Host "Waiting for service health..."
for ($i = 0; $i -lt 60; $i++) {
  try {
    $health = Invoke-RestMethod -Uri "$serviceUrl/api/v1/health" -TimeoutSec 10
    if ($health.status -in @("ready", "degraded")) {
      Write-Host "API health: $($health.status)"
      break
    }
  } catch {
    Start-Sleep -Seconds 10
  }
}

Invoke-WebRequest -Uri "$serviceUrl/" -UseBasicParsing -TimeoutSec 20 | Select-Object -ExpandProperty StatusCode | ForEach-Object { Write-Host "Web status: $_" }
Write-Host "Byte AWS URL: $serviceUrl"
